# railtrace

纸幅张力台换表后，复核员用**新起点**复查旧卷：同一段增减量从不同 i16 起点
回放，末态读数可能汇合，但累计“触轨次数”必须按新起点重新区分。`railtrace`
把题面 `RT01` 源卷单遍校验并打包成自描述的公开成品格式 `RTP1`，再通过受限的
`read(offset,n)` 冷查接口，在 **≤ 16 KiB 读取量**内回答任意前缀 `k` 与任意
i16 种子 `seed` 的 `(读数, 累计触轨次数)`。

纯 Python 标准库实现，无第三方依赖；Python 3.11（3.10+ 亦可）。

## 入口与运行清单

根目录 [`.pointwise-runtime.json`](.pointwise-runtime.json)（`version=1`、
`kind="cli"`）：

| 键 | argv | 作用 |
| --- | --- | --- |
| `setup` | `python3 -B -c "import railtrace; ..."` | 导入自检（无安装步骤） |
| `verify` | `python3 -B verify.py` | 全量回归；失败以非零退出码结束 |
| `demo` | `python3 -B demo.py` | 真实演示：拒件实报、同出口续收、汇合读数冷查 |

也可运行标准 `unittest` 套件：

```bash
python3 -B -m unittest discover -s tests -v
```

## API

```python
import railtrace as rt

# 1) 打包：chunks 是 RT01 源卷的 bytes 片可迭代对象（每片 <=4096B，空片忽略）。
sink = bytearray()
n = rt.pack(chunks, sink.extend)      # 好卷 -> 返回步数 N，并 append 一次成品
                                       # 坏魔数/非法步数/截断/错CRC/尾随 -> None
                                       # 且绝不调用 append；同一 sink 可继续收好卷

product = bytes(sink)

# 2) 冷查：read 只按成品字节偏移取 n 字节；计数包装器可统计请求字节总量。
def read(offset, n):
    return product[offset:offset + n]

reading, contacts = rt.at(read, k, seed)
# k ∈ [0, N] 的整数；seed ∈ [-32768, 32767] 的整数；非法抛 ValueError。
# k == 0 直接返回 (seed, 0)，且不调用 read。
```

题面样例：源卷步进 `[32767, 1, -1]`（N=3）：

```python
rt.at(read, 3,  0)   # -> (32766, 1)   # 32767+1=32768 严格越上界，夹紧并触轨 1 次
rt.at(read, 3, -1)   # -> (32766, 0)   # 全程在 i16 量程内；末读数同样是 32766
```

## 为什么冷查可以只读 ≤16 KiB

成品不是原始步进的简单拷贝：`pack` 单遍构建两级块索引（小块 256 步、大块
16384 步）。每个块保存：

- 块映射参数 `(A, P, Q)`，使块出口读数为 `clamp(x + A, P, Q)`，跨块 O(1) 推进；
- 块内每步导出的**种子切点**有序数组（i16）与 always 计数，使任意入口读数
  `x` 的块触轨数可由两次二分计数得到（每次探针只读 2 B）；
- 原始 i16 增量区仅用于查询末尾 < 256 步的直接回放。

因此 `at` 对 `N = 1_048_576` 的任意 `k` 的读取字节保守上界 < 8.7 KiB
（实测最坏约 5.6 KiB，含 48 B 头、索引、二分探针与 raw 尾）。成品最大
10,552,368 B ≈ 10.06 MiB ≤ 32 MiB。

完整字节布局与切点推导见 [FORMAT.md](FORMAT.md)。

## 目录

```
railtrace/
  __init__.py   公开 API：pack / at / build_product / encode_rt01 ...
  format.py     RTP1 常量、块分析与成品构建
  pack.py       RT01 流式校验与 pack(chunks, append)
  query.py      at(read, k, seed) 两级索引冷查
  rt01.py       RT01 夹具编码/分片辅助（verify/demo 使用）
verify.py       10 组回归（拒绝矩阵、续收、分片、差分、65536 种子穷尽、
                最大规模预算与正确性、清单校验），约 5 秒
demo.py         中文终端演示，退出码反映成败
tests/          unittest 契约套件
FORMAT.md       公开成品格式规范
.pointwise-runtime.json  运行清单
```

## 校验覆盖摘要（`verify.py`）

- 题面样例精确值与 `k=0` 零读取；所有非法 `k/seed` 抛 `ValueError`；
- 坏魔数、N=0、N=1048577、u32 最大、各级截断、错 CRC（改数据/改 CRC）、
  尾随、空片/空流：均 `None`、`append` 零调用、出口零字节；
- 同一出口先拒后收、再收第二卷；任意分片大小（含 1 B 与 4097 B）与空片
  产生逐字节相同的确定性成品；
- 40 组随机卷（跨 256/16384 边界与多种极值分布）对直接参考实现差分，
  每次查询计量 ≤ 16 KiB；
- `N=256` 小块路径对全部 65536 个种子穷尽比对；大块路径 400+ 种子/边界；
- `N=1_048_576` 两种对抗波形：成品 ≤ 32 MiB、战略+随机 `(k,seed)` 全部
  ≤ 16 KiB、`k=N/N-1` 与随机点与直接回放一致；
- 运行清单 JSON 形状与入口脚本存在性。
