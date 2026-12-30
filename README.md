# 模拟纯 Decode：并发扫描测试工具

这个包只负责输入准备、共享前缀预热和并发压测。请先读本文件；需要AI协助时，将本文件和目录交给AI，提供目标服务地址、模型名、tokenizer路径及vLLM版本即可。AI可以据此解释参数、帮选数据并生成命令。包内不包含过去实验的性能结果。

## 测试思路

向服务重复发送同一个长prompt。先用一次短输出请求预热prefix cache，正式请求复用此前缀，使计算以decode为主。默认输入是套chat template后的8193 tokens，输出上限1024；先扫描1/2/4/8/16/32/64/128/256并发，每档请求数=4倍并发。

这是通过HTTP请求和prefix cache模拟decode主导的负载，不是真正的PD分离：仍有请求接入、缓存查询、可能的未缓存尾部prefill。8193也不保证任何模型都恰好只剩1个未缓存token；缓存块、attention实现和缓存淘汰都影响这一点。需要从服务端确认缓存命中及执行shape，不能仅靠预热就宣称所有step均是纯decode。并发太高导致缓存不足、重计算或抢占时，应单独标注。

## 目录

- run_bench.py：只调用目标环境的vllm bench serve；不启动或停止模型服务。
- inputs/speed-default：我们原始性能实验用的单条SpeedBench输入，来源类别high_entropy。
- inputs/speed-low：low_entropy单条输入。
- inputs/gsm8k-seed42、gsm8k-seed43：不同题目的重复拼接定长输入。
- fixed-length/prepare.py：本地tokenizer套模板后核对精确长度的数据生成器。
- datasets/speed-bench：每类最多32条的16K原始候选小池，附源文件hash和原行号。不是完整数据集；原样本复现请直接用inputs，不要期待缩小候选池后同seed选到相同题。
- datasets/gsm8k/test.jsonl：完整1319题，包含原始question/answer；生成器只取question。
- MANIFEST.json、verify.py：包内逐文件完整性校验。

不含权重、tokenizer和Python环境。准备好的输入使用DeepSeek-V4.1-Flash-1017 tokenizer生成，记录在各manifest；其中 /path/to/ 为占位路径，数据路径相对于仓库根目录。运行时请使用下面的入口。

## 上手步骤

1. 在目标环境准备可用的vLLM服务，并开启prefix caching。客户端需要兼容的vLLM CLI；先运行vllm bench serve --help，核对custom数据、模板处理、header、num-warmups及save-detailed参数。客户端与服务端尽量同版本。
2. 在解压目录执行python verify.py。
3. 修改下面模型、tokenizer和服务地址，先dry-run检查命令，然后删掉--dry-run运行。每次--out必须是新目录。

```bash
python run_bench.py --base-url http://127.0.0.1:8100 --model dsv41 --tokenizer /path/to/DeepSeek-V4.1-Flash-1017 --out results/smoke --concurrency 1 --dry-run
python run_bench.py --base-url http://127.0.0.1:8100 --model dsv41 --tokenizer /path/to/DeepSeek-V4.1-Flash-1017 --out results/scan --concurrency 1 2 4 8 16 32 64 128 256
```

默认tokenizer-mode=deepseek_v41；其它模型用--tokenizer-mode auto，并重新生成该模型的定长数据。默认带X-data-parallel-rank=0，让业务全部进入DP0；目标只有单DP或不支持该头时传--dp-rank -1。工具不能单独证明服务确实按头路由，需要服务端确认。

工具先发1条输出上限1的请求预热；正式请求使用相同prompt。保存每档command.json、result.json、bench.log、window.json、metrics-before/after.txt。预热结果在warmup-prefix目录，不能混入正式统计。入口会等待running/waiting指标归零，校验全部请求成功以及总输入tokens=请求数×目标长度；指标不兼容或校验失败就停止，排查后再跑。指标扫描的是整个服务，最好使用无其它业务的服务。

## 如何挑数据

直接选择现成输入：用--data inputs/speed-low/custom.jsonl或--data inputs/gsm8k-seed43/custom.jsonl。默认ignore_eos=false，输出1024只是上限；遇到EOS提前结束是正常的。只有明确需要固定输出长度时加--ignore-eos，并在结果中说明；不同EOS设置的实验不能直接当同一负载比较。

类别名称描述来源分组，不保证在你的模型上有高采信率、低熵或固定输出长度。应先小并发试跑，看真实输出长度和模型表现再选择。比较两种服务配置时必须保持相同输入、模板、输出上限、EOS设置及采样参数，记录bench的sampling默认值。

重新选样或换模型时，先复用已有依赖，缺失再安装fixed-length/requirements.txt。生成器需要transformers、tokenizers、jinja2；deepseek_v41模式额外依赖目标vLLM实现。

```bash
python fixed-length/prepare.py --data-dir datasets/speed-bench --category low_entropy --seed 42 --input-len 8193 --tokenizer /path/to/model --tokenizer-mode auto --served-model my-model --output-len 1024 --output-dir generated/low
python fixed-length/prepare.py --source gsm8k --gsm8k-file datasets/gsm8k/test.jsonl --seed 43 --input-len 8193 --tokenizer /path/to/model --tokenizer-mode auto --served-model my-model --output-len 1024 --output-dir generated/gsm
python run_bench.py --model my-model --tokenizer /path/to/model --tokenizer-mode auto --data generated/low/custom.jsonl --out results/my-model
```

SpeedBench还可选择mixed、high_entropy，或不限定类别。seed改变选样顺序；候选不足以精确命中目标长度时会报错，需要补充数据或调整目标。GSM8K随机选一道题，重复同一道question再中间裁切到目标长度，不拼answer，也不是多题准确率评测。它不会为了适配长度自动换另一道题。

custom.jsonl存未套模板的用户文本；生成器临时套chat template验证长度，bench运行时再套一次。不可手动把模板字符串再塞进文件。更换模型/模板后旧文件不再保证8193；改变输入长度时同时设置运行入口--expected-input-len，例如4097。--output-len控制输出上限，--requests-multiplier控制每档总请求数。

## 怎么看结果

按并发列出output throughput(tokens/s)、mean/median/P99 TPOT、ITL、TTFT、完成/失败数、总输出tokens、实际输出长度与测试时长。字段以该版本result.json为准。TPOT是每个请求的平均输出token耗时，ITL是流式输出间隔；它们不等于设备单step耗时。不要用HTTP数据代替GPU内核计时。

4倍并发是快速扫描，不能保证稳定态；正式结论建议每档增加请求数并重复3次，报告中位数和轮间波动。两套配置的吞吐收益=新吞吐/基准吞吐-1，TPOT改善=1-新TPOT/基准TPOT。更换配置前排空请求；尽量同服务、同机器、同数据做比较，避免混入其它负载。

需另外保存服务启动参数、vLLM commit/版本、硬件/并行配置、tokenizer与模板摘要、缓存命中、显存/抢占信息。客户端只保存metrics前后快照，不证明中途没有抢占，也不会自动采集服务日志。压测工具不申请GPU、不操作容器、不结束服务。

## 数据来源

GSM8K来自https://github.com/openai/grade-school-math，源文件摘要见datasets/gsm8k/source-manifest.json（其中train条目只作来源记录，本包不含train）。SpeedBench小池源于本机既有throughput_16k.jsonl，溯源见datasets/speed-bench/provenance.json。各组成数据的使用条件由原来源规定。
