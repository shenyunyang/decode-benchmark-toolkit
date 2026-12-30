"""Portable vLLM benchmark driver; no server lifecycle or reservation actions."""
import argparse, json, subprocess, time, urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url',default='http://127.0.0.1:8100')
    p.add_argument('--vllm',default='vllm')
    p.add_argument('--model',required=True)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--tokenizer-mode',default='deepseek_v41')
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'inputs/speed-default/custom.jsonl')
    p.add_argument('--concurrency',type=int,nargs='+',default=[1,2,4,8,16,32,64,128,256])
    p.add_argument('--requests-multiplier',type=int,default=4)
    p.add_argument('--output-len',type=int,default=1024)
    p.add_argument('--expected-input-len',type=int,default=8193)
    p.add_argument('--dp-rank',type=int,default=0,help='-1 omits DP routing header')
    p.add_argument('--ignore-eos',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if min(a.concurrency+[a.requests_multiplier,a.output_len,a.expected_input_len])<=0:p.error('lengths, counts and concurrency must be positive')
    if not a.data.is_file():p.error('dataset does not exist')
    if a.out.exists():p.error('output directory already exists; use a fresh directory')
    def http(path,body=None):
        req=urllib.request.Request(a.base_url.rstrip('/')+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as r:return r.read().decode()
    def drain():
        for _ in range(120):
            text=http('/metrics')
            values=[float(s.rsplit(' ',1)[1]) for s in text.splitlines() if s.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
            if values and sum(values)==0:return
            time.sleep(1)
        raise RuntimeError('cannot confirm idle service from metrics')
    def command(c,n,length,d,label):
        cmd=[a.vllm,'bench','serve','--backend','openai','--endpoint','/v1/completions','--base-url',a.base_url,'--model',a.model,'--tokenizer',a.tokenizer,'--tokenizer-mode',a.tokenizer_mode,'--dataset-name','custom','--dataset-path',str(a.data.resolve()),'--num-prompts',str(n),'--max-concurrency',str(c),'--custom-output-len',str(length),'--num-warmups','0','--extra-body',json.dumps({'ignore_eos':a.ignore_eos}),'--request-id-prefix',label+'-','--save-result','--save-detailed','--result-dir',str(d.resolve()),'--result-filename','result.json']
        if a.dp_rank>=0:cmd+=['--header','X-data-parallel-rank='+str(a.dp_rank)]
        return cmd
    def bench(c,n,length,label):
        d=a.out/label
        cmd=command(c,n,length,d,label)
        if a.dry_run:print(json.dumps(cmd));return
        d.mkdir()
        (d/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
        (d/'metrics-before.txt').write_text(http('/metrics'),encoding='utf-8')
        start=time.time()
        with (d/'bench.log').open('w',encoding='utf-8') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        drain()
        (d/'metrics-after.txt').write_text(http('/metrics'),encoding='utf-8')
        r=json.loads((d/'result.json').read_text())
        if r['completed']!=n or r['failed']!=0:raise RuntimeError('incomplete benchmark')
        if r['total_input_tokens']!=n*a.expected_input_len:raise RuntimeError('input token count mismatch; check tokenizer/template')
        (d/'window.json').write_text(json.dumps(dict(start=start,end=time.time(),concurrency=c,requests=n,warmup=label.startswith('warmup'),ignore_eos=a.ignore_eos)),encoding='utf-8')
    if not a.dry_run:
        a.out.mkdir(parents=True)
        (a.out/'configuration.json').write_text(json.dumps(vars(a),default=str,indent=2),encoding='utf-8')
        drain()
    bench(1,1,1,'warmup-prefix')
    for c in a.concurrency:bench(c,a.requests_multiplier*c,a.output_len,'c'+str(c))

if __name__=='__main__':main()
