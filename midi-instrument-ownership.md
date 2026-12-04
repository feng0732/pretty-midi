# SMF 导入为乐器声部后的演奏归属分析

本文分析 `pretty_midi`（下称 PM）如何把 Standard MIDI File（SMF）读入为 `PrettyMIDI.instruments`，以及写回 SMF 时重新形成轨道/通道/音色。核心结论：

> **PM 的“声部”不是 SMF 的轨道、也不是 SMF 的通道，而是读入过程中由 `(program, channel, track)` 三元组形成的一个“程序纪元”分组。** 写回时三元组中的 `channel` 和 `track` 被丢弃并重新分配，只保留 `program`；因此“同一通道上的连续演奏”“原始轨道编号”“原通道上的控制信息”这些归属关系在读入与写回之间大部分不可还原。

下文所有“实现事实”均来自源码与对仓库内 `example.mid` 的实测；改进建议单独标注。

---

## 1. 分组如何形成（读入路径）

入口 `PrettyMIDI.__init__`（`pretty_midi/pretty_midi.py:65`）先用 `mido` 解析，把各轨道事件时间转为绝对 tick（`:90-95`），再调用 `_load_instruments`（`:129`）。分组逻辑全部在 `_load_instruments`（`:280-440`）。

### 1.1 分组的键

`instrument_map` 是以 **`(program, channel, track)`** 为键的 `OrderedDict`（`:296`）。`__get_instrument(program, channel, track, create_new)`（`:303`）的行为：

- 若 `(program, channel, track)` 已存在，返回已有 `Instrument`（`:311-312`）。
- 否则在需要时新建 `Instrument(program, is_drum, track_name_map[track_idx])`（`:318-321`），其中 `is_drum` 仅由 `channel == 9` 决定（`:319`）。
- 最终 `self.instruments = [i for i in instrument_map.values()]`（`:440`），顺序即首次创建顺序，也就是“首次出现主键”的顺序。

因此 **PM 声部 = 同一文件内、同一轨道、同一通道、同一当前 program 的所有音符**。它既不是“轨道 = 声部”，也不是“通道 = 声部”。

### 1.2 program 的归属判定：看 note-off，而非 note-on

每个轨道内维护 `current_instrument = np.zeros(16)`（`:349`），每遇到 `program_change` 就更新该通道的当前 program（`:356-358`）。

关键实现事实：**音符归属使用的是“note-off 时刻”的 `current_instrument[event.channel]`**。在 `note_off`（或 velocity 0 的 `note_on`）分支中：

```
program = current_instrument[event.channel]        # :397
instrument = __get_instrument(program, event.channel, track_idx, 1)  # :401-402
instrument.notes.append(note)                      # :404
```

`note_on` 分支（`:360-364`）只把 `(event.time, velocity)` 记入 `last_note_on[(channel, note)]`，不记录 program。所以：

- **一个音符全程由 program 10 发声、但在 note-off 之前发生了 program→20 变化，则该音符会被归到 program 20**。实测（`program_change` 在两 epoch 之间、音符跨越该点）得到唯一声部 `prog=20`，原 program 10 舞台丢失。
- 若 program 切换发生在 note-off **之后**（同一 tick 先说 off 再 program），则音符仍归旧 program。实测：同一 tick 上 “note_off 先、program_change 后” → 归 prog 10；反过来 → 归 prog 20。**归属依赖同 tick 内的事件排序。**

### 1.3 音高配对：只按通道 + 音高，只在本轨道内

`last_note_on` 以 `(channel, note)` 为键（`:362-364`），note-off 时关闭该键下所有**起始 tick 不等于 off tick**的开启音符（`:380-383`），并在“同 tick 有 on/off 混合”时保留同 tick 的 on（`:384-409`）。

这带来两个事实：

1. **音高配对跨 program 边界**：因为 key 不含 program，两个 program 下同音高的音符共享同一个配对队列。
2. **配对严格限制在同一轨道内**：`last_note_on` 在每个 track 循环开头重建（`:346`，循环 `for track_idx, track in enumerate(...)` `:342`）。跨轨道拆分的 note-on/note-off 无法配对，音符直接消失（实测两轨道分别放 on 和 off → `instruments` 为空）。
3. 没有被 off 关闭的悬挂 note-on 不会生成音符（`:370` 检查才进入）。

另有明确限制：**音符在不到 1 tick 内 on/off（零时长）会被丢弃**，因为 `notes_to_close` 排除了 `start_tick == end_tick` 的项（`:380-383`）。

### 1.4 控制信息的归属与“散兵（straggler）”机制

pitch bend（`:414-425`）与 control change（`:427-438`）都按**事件到达时的 `current_instrument[channel]`** 取 program，并以 `create_new=0` 调 `__get_instrument`。`create_new=0` 的逻辑（`:313-340`）：

- 若 `(channel, track)` 有 “straggler” 就返回它（`:315-316`）；
- 否则新建一个不注册进 `instrument_map` 的临时 `Instrument`，存入 `stragglers[(channel, track)]`（`:333-339`）。straggler **不记录 program**（注释 `:336-338` 明说忽略 program），目的是收留“首个 note-on 之前出现的控制事件”。

等到该 `(channel, track)` 真正因某个 note-off 创建首个正式声部时，straggler 的 `control_changes` / `pitch_bends` **按列表对象引用移交**给该声部（`:324-327`）：

```
instrument.control_changes = straggler.control_changes
instrument.pitch_bends = straggler.pitch_bends
```

注意这两条赋值**只发生在第一个 create_new 的声部**。straggler 对象仍留在 `stragglers` 里，后续在“尚无音符的 program 纪元”里到达的控制事件还会命中同一个 straggler（`:315-316`），从而继续写进**同一个 list 对象**。

#### 实测造成的后果

**（a）控制信息会在多个声部之间“共享同一 list”（别名）**。同一 `(channel, track)` 上，若第一个纪元之前存在控制事件，且后续纪元在它首个 note-on 之前又有控制事件，则多个 `Instrument` 的 `control_changes` 会指向同一个 list。例如两纪元 → 两个声部 cc 列表 `id` 相同；三纪元场景（名前 CC + 第三纪元前 CC）实测三个声部共享一个 list，各自看到全部控制事件。对 `.append`、`crop`、`adjust_times` 以列表整体替换/就地修改都会同时影响所有共享声部；`instruments[0].control_changes.append(...)` 后 `instruments[1].control_changes` 也变了（已实测）。pitch_bends 同理。

**（b）对不产生音符的 program，控制信息会起“垫场”作用或被丢弃**。若某 program 之后只出现控制事件、没有 note-on/off，则这些事件写入 straggler，永远不会被任何正式声部认领，读入后整体消失（实测：program 0 有音符，之后切到 51 只发 CC 而无音符 → CC 丢失）。**只含控制事件、没有音符的通道同样不产生声部**：`example.mid` 的 CC 只在有乐器音符的通道上；若单独造一个只有 CC/pitch bend 的通道，`instruments` 为空（实测 E）。这也意味着程序化构造“只有 CC 的 Instrument”写回后再读会变成 0 个声部（实测）。

**（c）通道级状态被复制进每个纪元**。Volume(7)/Pan(10)/Modulation(1) 等语义上是通道级状态，但如果它们落在早期纪元，会被 straggler 机制带给后续纪元（别名，见 (a)）。写回时每个声部各自发一次，于是“一份通道状态”变成 N 份。实测原始 2 个 CC + 1 个 pitch bend 写成 4 个 CC + 2 个 pitch bend。对 `example.mid` 具体而言，每个通道只出现一个 program（§1.5），所以没有跨 program 的复制：读入 2384 个 CC、305 个 pitch bend，写回再读仍是 2384 / 305（实测）。但其中的通道级 CC（7/10/11/91/93）会随该通道唯一声部一起进入该声部；一旦该通道出现第二个 program，同样的机制就会把它们复制成多份。

### 1.5 `example.mid` 的实际分组

`example.mid` 是 **type 0**（单轨道，96 tpb），13 个非 9 通道每种只出现一次 program change，通道 9 保持 program 0。PM 读出 13 个声部，顺序即“首次发声顺序”（见下表）。因为每条通道只有一个 program，本例的 `(program, channel, track)` 分组恰好等于“每通道一个声部”；但这只是巧合，不是规则保证。

| 声部 | program | is_drum | 原通道 | 音符数 | 首次 tick | 末次 tick |
|---|---|---|---|---|---|---|
| 0 | 0 | True | 9 | 888 | 384 | 57802 |
| 1 | 52 | False | 2 | 505 | 816 | 52926 |
| 2 | 0 | False | 0 | 1748 | 2399 | 57885 |
| 3 | 65 | False | 3 | 325 | 3555 | 57833 |
| 4 | 33 | False | 1 | 411 | 6240 | 55094 |
| 5 | 29 | False | 11 | 232 | 16413 | 53688 |
| 6 | 29 | False | 12 | 252 | 16415 | 53665 |
| 7 | 52 | False | 4 | 241 | 17187 | 33404 |
| 8 | 29 | False | 7 | 105 | 18311 | 57796 |
| 9 | 52 | False | 5 | 34 | 25870 | 33408 |
| 10 | 52 | False | 6 | 39 | 25967 | 33729 |
| 11 | 29 | False | 10 | 164 | 36962 | 54322 |
| 12 | 29 | False | 8 | 12 | 53112 | 54311 |

每条通道的 `program_change` 都出现在其首个音符之前（program 先于音符）；`example.mid` 的 CC 每通道一组 7/10/11/91/93（外加乐器专属 CC，如通道 3 有 1015 个 CC1），其中每通道约 5 个 CC 落在首个音符之前（共 69 个），其余 2315 个落在首个音符之后。

### 1.6 关键字和字段的精度限制（读入侧）

- `program` 来自 `np.int64` 的 `current_instrument` 数组，实测声部的 `program` 类型是 `numpy.int64`，不是 `int`。
- 所有声部共用同一个 `track_name`：`example.mid` 13 个声部的 `name` 都是 `'Bohemian  GM'`（取自唯一轨道的 `track_name`）。`track_name_map` 按 track 索引记录（`:352-354`）；若 `track_name` 出现在首个音符之后才出现，先前创建的声部仍为空名，后续新建的声部才有名（实测 mid-file 的 `track_name` 不作用于已建声部）。
- 时间签名/调号只从 track 0 读取（`:206`, `:173`），歌词/文本从所有轨道合并（`:219-242`）。多轨文件若把 meta 放在非 0 轨，会得到 `RuntimeWarning`（`:120-126`）。

---

## 2. 写回路径：重建了哪些、丢失了哪些

`PrettyMIDI.write`（`pretty_midi/pretty_midi.py:1398`）作为反向映射。

### 2.1 每个声部写成一个新轨道，并重新分配通道

- 先写一个仅含 tempo/time/key/lyric/text 的 timing 轨道（`:1457-1506`）。
- 然后 **对每个 `instrument` 新建一个 `MidiTrack`**（`:1512-1514`）。因此声部数 → 输出轨道数（+1 timing 轨）。
- 通道分配：`channels = list(range(16))` 去掉 9（`:1509-1511`），非鼓声部取 `channels[n % 15]`（`:1524`）——**按声部在列表中的序号轮转分配**，与原始通道无关。鼓一律用 9（`:1520-1521`）。
- 每个声部写一个 `program_change`（`:1526-1528`），program 保留，但 **`channel` 与 `track` 归属不再保存**。

`example.mid` 的写回实测：13 声部 → 14 轨道（1 timing + 13）。原通道 → 新通道映射如下（含 program）：

| 声部 | 原通道 | 新通道 | program |
|---|---|---|---|
| 0 | 9 | 9 | 0 |
| 1 | 2 | 1 | 52 |
| 2 | 0 | 2 | 0 |
| 3 | 3 | 3 | 65 |
| 4 | 1 | 4 | 33 |
| 5 | 11 | 5 | 29 |
| 6 | 12 | 6 | 29 |
| 7 | 4 | 7 | 52 |
| 8 | 7 | 8 | 29 |
| 9 | 5 | 10 | 52 |
| 10 | 6 | 11 | 52 |
| 11 | 10 | 12 | 29 |
| 12 | 8 | 13 | 29 |

也就是原通道 0 的声部被写到新通道 2，原通道 1 的声部被写到新通道 4，依此类推。**原来的“通道 0 上的钢琴”这一事实在写回后无法从文件推回**，只能依靠声部 program 或 track name 推断。

### 2.2 `is_drum` 的落点

鼓声部 program 与 `is_drum` 一并写入：`is_drum` → channel 9，program 照写（`:1512-1528`）。读回时 `is_drum` 仍由 channel==9 恢复，因此单个鼓声部自身循环没问题。但若多轨文件被展平成 type 0（多鼓声部共享通道 9），读入时这些音符会被按“不同 program”拆成多个声部；反过来写回时每个声部都是通道 9，重新 flatten 时会因 note-off 时 program 已变而**全部归到最后一个 program**（实测：三个鼓声部 program 0/5/10 各自一音符，展平并排序后重读 → 只剩 1 个 program 10 声部，三个音符）。这暴露了“归属依赖 note-off 时 program”的根本脆弱性。

### 2.3 音符、控制信息的事件生成与排序

音符写为 `note_on`（velocity = note.velocity）和 `note_on` velocity 0（`:1530-1538`）；pitch bend/CC 照写（`:1539-1550`）。然后按 `event_compare` 排序（`:1551-1552`, 定义 `:1412-1455`）。该比较器 **同一 tick 的次级排序**：

- `program_change` 在 `pitchwheel` 之前（6×256² vs 7×256²）；
- `control_change` 排在 `note_off` 之后、`note_on` 之前（8 vs 9/10）；
- `note_off` 先于 `note_on`；同为 `note_on` 时按 `note` 再按 `velocity` 升序。

注意：**它不区分同一 tick 上“先 on 后 off”的原始顺序，而是强制把 off 放在 on 前面（`event_compare` 的 9/10 分级）**。另外对同一 tick、同音高、前一个 note_on 非零后一个为零的特殊交换（`:1556-1564`）会再看一遍相邻事件。由于排序器把所有 `note_off` 排到 `note_on` 前，同一 tick 的 `program_change` 又排在 `pitchwheel`/`control_change`/`note_off` 前，于是读入时 c）所述的“note-off 时 program”仍会工作——但**原文件里同 tick 的控制事件 / program / note 的原始先后关系已被重排**。实测：源文件同一 tick 上先 CC11=100 后 CC11=0，读入顺序保持 100、0；写成再读后变成 0、100（因为 `control_change` 次级按 `number*256+value` 升序排序）——同一 tick 上 **两 CC 的顺序被越序**。

### 2.4 写回终态：一次“稳定但已变形”的固定点

对 `example.mid` 做 1、2 次 write→read，声部数（13）、每声部 notes/cc/pitch bends 均不变（实测 pass1、pass2 签名相同）。也就是说写回是“分组稳定”的：第二次读回不会再合并或拆分。**但稳定不等于无损**——它稳定在一个“每声部一轨道、通道已重排”的版本上。

在事件层面（忽略通道号、按 program 归并后），source 与 write 的音符、CC、pitch bend 多重集相等（实测）。可是：

- **CC/PB 数量膨胀**：源 2 CC + 1 PB 的两个纪元样例，读入 4 CC + 2 PB，写回仍写 4 CC + 2 PB。因为共享/复制的控制列表被“每个声部各写一份”。
- 原通道上的通道级状态（Volume/Pan/Program 之外的 Bank 等）**没有被按通道恢复**；每个声部各带一份。
- **Bank Select（CC0/CC32）不参与分组**。两个 bank 下同 program 的两个音符在 `(program, channel, track)` 里同键，实测被合并成一个声部（两个 pitch 都在）；写回时只会写一份 CC0 序列和一份 program，若两 bank 实际不同则音色不同却被合并，无法还原。

---

## 3. 沿同一演奏时间线：音色状态如何影响音符起止与控制信息

用一个人工构造的两纪元时间线（96 tpb，单轨道、单通道 0）说明机制。把 tick 与秒都对齐给同一时间线（120 BPM 下 96 tick = 0.5 s）。

```
tick  0  program_change 10          # 纪元 A：program 10
tick  0  note_on  pitch=60 vel=100  # 音符 1 开始（program 10）
tick 48  CC11 = 90                  # 表达：modulation（在 A 内）
tick 48  pitchwheel = 200           # 弯音（在 A 内）
tick 96  note_on  pitch=60 vel=0    # 音符 1 结束（仍在 A）
tick 96  program_change 20          # 纪元 B：program 20
tick 96  note_on  pitch=62 vel=100  # 音符 2 开始（program 20）
tick144  CC7 = 80                    # 音量（在 B 内）
tick192  note_on  pitch=62 vel=0    # 音符 2 结束
```

**读入后的归属**（实测）：

```
声部 prog=10: notes=[(60, 0.0→0.5)]
声部 prog=20: notes=[(62, 0.5→1.0)]
CC11@0.25、CC7@0.75、PB200@0.25 同时出现在两个声部的 control_changes / pitch_bends（同一个 list）
```

同一时间线上的解释：

1. **音色状态只改变“归属键”，不改变音符实际起止的秒值**。音符 1 的起止读的是 note-on/off tick 对应的 `__tick_to_time`（`:390-391`），与 program 无关；program 只决定它进入哪个声部（note-off 时 `:397`）。所以“同一时间线上的音符起止”是逐 tick 保留的（88 分度：`tick_to_time` 基于 `_tick_scales`，两者都保留）。
2. **控制信息的时间戳也按 tick 保留**（`:416-417`, `:428-430`），但它的“所属声部”由事件到达时 `current_instrument`（`:419`, `:432`）决定——因此 CC11/PB200 记为 A 的控制，CC7 记为 B 的控制；但因为 straggler/别名，A、B 两个声部实际都看到全部控制。
3. **跨越 program 变化的音符被错误归属**：若把 note-on/off 拉长、使 note-off 落到 program 20 之后（note-on 仍在 program 10 下），该音符会被归到 program 20，尽管它前半段由 program 10 发声。实测（长音 60 在 program10 下开始、中途切到 program20、在 program20 下 note-off，同时 program10 纪元另有一个短音 64）：音高 60 归入 prog=20，prog=10 声部只剩短音 64，音符前半段的“program10 演奏事实”并无声部承载。
4. **同 tick 顺序敏感**：若 `note_off` 与 `program_change` 在同一 tick 且 program 在前，off 时 current program 已是新值，音符跨入新声部（实测 prog-before-off 得到 20 声部）；off 在前则归旧声部（实测 10）。原文件的同 tick 排列决定归属，PM 本身不保存这一顺序，写回时也会重排。
5. **控制信息的归属与别名**：同一时间线上 CC11/PB200（在 A 内）与 CC7（在 B 内）原本各自发生一次，但 straggler 机制让它们进入一个共享的 list（`:324-327`）；于是两个声部都看到 CC11@0.25、CC7@0.75、PB200@0.25。按声部编辑 A 的音量会同时改到 B，反之亦然。

**写回同一时间线**（实测 raw）：

```
timing track: tempo/time signature
track1 (ch0): tick0 program10; tick0 note_on60; tick48 pitchwheel200; tick48 CC11=90;
              tick96 note_on60(vel0); tick144 CC7=80
track2 (ch1): tick0 program20; tick48 pitchwheel200; tick48 CC11=90;
              tick96 note_on62; tick144 CC7=80; tick192 note_on62(vel0)
```

对照：音符事件的绝对 tick 保持（60 的 on/off 仍在 0/96，62 仍在 96/192）；但 **(1)** 原 ch0 分裂为 ch0/ch1；**(2)** 每份共享的 CC/PB 被同时写给两个轨道，源中 1 个 CC11、1 个 PB 变成各自的 2 份；**(3)** 在 track2 里 CC11（tick48）落在 note62 的 on（tick96）之前、CC7（tick144）落在 on 与 off 之间——tick 顺序本身未变，但这些控制信息在 track2 里已属于 program20 声部，而它们在源里语义上属于通道 0 的全局状态；**(4)** 顺序在同 tick 上被 `event_compare` 决定（`note_off` 一律排在 `note_on` 之前），源文件中若靠同 tick 的 on-before-off 维持一个悬挂音或在同 tick 先开新音再关旧音，写回后该先后关系被改成 off-before-on，重读可能改变音符配对。

---

## 4. 现有归组是否足以支持“按原声部编辑”

结论：**对 `example.mid` 这类“每通道单 program”文件，按声部编辑基本可用；对一般 SMF，不足以安全地按原声部编辑。**

依据（全部为实测/源码事实）：

1. **声部身份不携带原轨道、原通道**。`Instrument` 只有 `program / is_drum / name / notes / pitch_bends / control_changes`（`instrument.py:42-51`；实测实例属性仅此六项）。原 `channel`、`track_idx` 只存在于读入栈帧，不留存。写回按顺序重排通道（`:1524`）。所以“这是原通道 3 上的 Horn”无法在对象里表达，只能靠 program/名字猜测。
2. **原轨道编号完全丢失**。同一 `(program, channel)` 跨两个轨道会形成两个声部（实测 J：program 10 在轨道 0/1 → 两个声部各 1 音符），但两声部都无轨道字段；写回时被写成两个新轨道——**恰好轨道数对了，但不是原轨道内容**。而若原文件把某一段音符拆在两条轨道的同一通道（type 0→1 的拆分），跨轨配对失败，音符整体消失（实测 K）。
3. **program 纪元的归组依赖 note-off 时刻**（`:397`），当音色在音符发声期间切换时会错误归组（见 §3）。现代编曲软件很多在音符中途发 program_change，这使“原声部”在 PM 里不是原软件所认为的声部。
4. **控制信息随时态复制并别名共享**，编辑任一共享声部会污染其他声部（§1.4a），无法做到按声部独立编辑通道级控制。
5. **不产生音符的 program/通道不被建模**（§1.4b）：只有 CC 的辅助轨道、或只发 CC 的通道，在 PM 中直接消失；若原声部的“演奏”包含这类纯控制信息，这些演奏事实在被读入时就已不可还原。
6. **Bank Select 不参与分组（§2.4）**，同名 program 跨 bank 被合并，无法按实际音色拆分。
7. **同 tick 顺序在每个声部内被规范排序**（`:1412-1455`），原始事件先后无法还原；这直接影响“off-before-on / on-before-off”决定的音高配对结果。
8. **音符的丢失/收缩**：零时长音符丢弃（`notes_to_close` 排除 `start_tick == end_tick`，`:380-383`）、未被 off 关闭的悬挂 note-on 丢弃（`:370`）、跨轨道拆分的 on/off 无法配对。这些都会让“原声部里的一段演奏”在 PM 中不存在，无法按原声部编辑。

可安全使用的部分：`example.mid` 每个通道一个 program、音符与元数据都在轨道 0，`write→read` 多次保持声部签名稳定，可把每个声部当作独立“乐器声部”做编辑（改音高、力度、时长、增删音符），且 `example.mid` 的通道级 CC 都恰好随首个声部生成因而新文件能保持每声部一致的控制状态。**但“按原声部”的轨道/通道语义已不可用；唯一还能回推原声部的线索是 program 与 track_name，而 track_name 对所有声部相同（`example.mid` 全部是 `'Bohemian  GM'`）。**

---

## 5. 实现事实 vs 改进建议

### 5.1 实现事实（不可争议）

| # | 事实 | 位置 |
|---|---|---|
| F1 | 分组键 `(program, channel, track)`；声部 = 首次创建顺序 | `pretty_midi.py:296, 311-312, 440` |
| F2 | 音符归属用 note-off 时刻的 `current_instrument[channel]` | `:397-402` |
| F3 | 音高配对 key 为 `(channel, note)`，只在本 track 内，跨 program | `:346, 362-364, 380-383` |
| F4 | 控制/PB 按到达时 program 归属；straggler 只存在首个 note-on 前，且忽略 program | `:315-339` |
| F5 | straggler 列表按引用移交首个正式声部；多个纪元可共享同一 list | `:324-327` |
| F6 | 写回每声部一轨，channel 按 `n % 15` 轮转重分配，原 channel/track 不写 | `:1509-1528, 1524` |
| F7 | 同 tick 事件被 `event_compare` 强制排序（program<control<off<on） | `:1412-1455` |
| F8 | `Instrument` 无 channel/track 字段；`program` 为 `np.int64` | `instrument.py:42-51` |
| F9 | Bank Select (CC0/32) 不参与分组 | `:296, 311-312`（键无 bank） |
| F10 | 零时长音符丢弃、悬挂 note-on 丢弃、不产生音符的程序/通道不建声部 | `:380-383, 370, 315-340` |
| F11 | `example.mid`：type 0、单轨、13 声部、写回 14 轨（1 timing + 13）、两次往返声部签名稳定、按 program 归并后事件多重集相等；因每通道只有一个 program，本例 CC/PB 数量不膨胀（2384/305 保持） | 实测 |

### 5.2 改进建议（与事实分离）

> 以下为改进方向，不代表现有实现；均以“保留原归属”为目标设计，供后续修改参考。

1. **在 `Instrument` 上保存来源元数据**：增加只读的 `source_channel`、`source_track`（以及 `source_track_index`）并在 `__get_instrument` 创建时记录。写回时若存在这些字段，优先沿用原 channel/track，否则才走轮转分配。最小侵入的写法是 `Instrument.__init__` 增可选参数并在 `_load_instruments` 传入。
2. **分组键补上 bank**：`instrument_map` 键扩为 `(bank, program, channel, track)`；把 CC0/CC32 状态（或把 `current_bank[channel]` 传入）纳入 `__get_instrument`，从而把跨 bank 同 program 区分开。
3. **把音符归属改为 note-on 时刻的 program**（或记录 `(start_program, end_program)`），避免“切换在发声中途”时归属错乱；对跨越切换的音符，至少保留开始时的 program 并在写回时按该 program 生成，避免把演奏前半段掩盖。
4. **解决 straggler 别名**：在 straggler 移交给首个声部时**深拷贝**，或为后续“无音符纪元”的控制事件单独建临时缓冲而非复用同一 list；至少让 `Instrument.control_changes` 在每个声部独立可写。
5. **为纯控制演奏保留声部**：当某 `(program, channel, track)` 只有控制事件时，仍按“首个控制事件”创建声部（或写回时保留其控制轨道），避免“只发 CC 的声部”在读入即消失。
6. **保存并恢复同 tick 事件原始顺序**：在 `Instrument` 侧记录事件的原始 `(tick, order)`，写回时在次级排序之上按该 order 打破平局；或至少对“同一 tick 的 note_on/note_off/pitchwheel/CC”保留原始先后，避免 off-before-on 规整改变配对结果。
7. **显式记录原始轨道名与轨道拆分**：为 `Instrument` 增加 `source_track_name`，并在写回时用同名/track 作为跨声部的原轨道边界；或提供 opt-in “preserve original layout” 的 `write(..., preserve_layout=True)`，按来源 channel/track 原样聚合，而默认保持现状。
8. **减少控制状态复制**：将通道级 CC（7/10/11 等）建模为“通道共享状态”物件（每次编辑只改一份，写回时只写一次到对应通道），而不是复制进每个声部；这与当前 `Instrument.control_changes` 公开 API 冲突，需设计迁移策略（例如在写回阶段对同源 channel 的 CC 去重）。

---

## 附录：可复现实验摘要

以上均以仓库内 `.venv` 的 `mido` + `pretty_midi` 构造 `mido.MidiFile` 后传入 `PrettyMIDI(mido_object=...)` 复现：

- 程序中途切换两纪元：归属到 note-off 时 program；3 个纪元时 3 个声部共享同一 CC list。
- 同 tick off/program 顺序：off 在前 → 旧声部；program 在前 → 新声部。
- 只有 CC 的通道 / 只有 CC 的 program 尾部：声部不产生、事件丢失。
- 两轨拆分同通道同一 program：2 个声部；跨轨 on/off：0 音符。
- 零时长 on/off：0 音符。
- `example.mid`：读 13 声部；写 14 轨（1 timing + 13）；两次往返签名稳定；按 program 归并后 note/CC/PB 多重集相等；逐一通道映射见 §2.1。
