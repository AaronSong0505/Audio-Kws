---
frameworks:
- 其他
license: Apache License 2.0
tasks:
- keyword-spotting
---

sherpa 中自定义唤醒词模型，训练数据为 wenetspeech L （10000 小时）数据，模型大小约为 3.3 M， 建模单元为拼音（声母 + 韵母）。
使用 icefall 训练，已转换为 onnx 格式，此仓库主要是给 sherpa-onnx 这个 inference 引擎使用。

#### Clone with HTTP
```bash
 git clone https://www.modelscope.cn/pkufool/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.git
```