| model                          |       size |     params | backend    | ngl | type_k | type_v |  fa | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -----: | -----: | --: | ------------ | --------------: | -------------------: |
| gpt-oss 20B unknown, may not work |  12.83 GiB |    20.91 B | Vulkan     |  99 |   q8_0 |   q8_0 |   1 | Vulkan1      |           pp512 |     4807.44 ± 423.65 |
| gpt-oss 20B unknown, may not work |  12.83 GiB |    20.91 B | Vulkan     |  99 |   q8_0 |   q8_0 |   1 | Vulkan1      |           tg128 |        141.56 ± 0.51 |

build: 467be7e23 (13269)
