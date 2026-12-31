# seg-lab · 像素实验室

[中文](#中文) · [English](#english)

一个写给初学者的单页互动教学网站：用真实模型演示**实例分割**——不止告诉你“框里有什么”，还给每个物体描出逐像素的轮廓。从英雄图上的三张真实遮罩开始，到控制台里可调的阈值与开关，再到“掩码解剖台”把一张遮罩拆成 32 张共享原型与 32 个系数，最后用一幅示意场景讲清语义分割与实例分割的区别。支持**中英双语**切换，语言选择保存在本地浏览器。

所有推理都在浏览器本地完成（ONNX Runtime Web；YOLOv8n-seg / Mask R-CNN / DeepLabV3 三个模型可随时切换对比），图片不会上传到任何服务器。

## 中文

### 快速开始

```bash
npm install
npm run dev        # 本地开发，默认 http://127.0.0.1:5175
npm run build      # 构建到 dist/（含离线模型、ONNX Runtime、字体、示例图）
npm run preview    # 预览构建产物 http://127.0.0.1:4175
npm run qa         # 冒烟测试（需先启动 preview，参见下文「测试」）
```

> 构建脚本采用 `vite build && node scripts/copy-public.mjs`：`vite.config.js` 设置了 `publicDir: false`，静态资源在构建后由跨平台 Node 脚本复制进 `dist/`，不依赖 POSIX `cp`；开发模式下由 `servePublicInDev` 中间件托管 `public/`（并补齐 `.wasm`、`.onnx`、`.mjs` 的 MIME 类型）。站点内全部资源使用相对路径、`base` 为 `'./'`，`dist/` 放在域名根目录或任意子路径下都可以。
>
> ONNX Runtime 的胶水代码里带有一句 `new URL('ort-wasm-simd-threaded.wasm', import.meta.url)`，Vite 会把它当成资源再产出一份带 hash 的 wasm；运行时实际从 `public/vendor/ort/` 加载（见 `src/segmenter.js` 的 `wasmPaths`），所以 `vite.config.js` 里的 `dropBundledOrtWasm` 插件会把这份多余副本从产物中剔除。

### 在线演示（GitHub Pages）

仓库已配置 `.github/workflows/deploy.yml`：推送到 `main` 分支后，GitHub Actions 会自动执行 `npm ci && npm run build`，并把 `dist/` 发布到 GitHub Pages。

- 首次使用前，在仓库 **Settings → Pages → Build and deployment** 中把 **Source** 设为 **GitHub Actions**（如果已通过 API 开启则可跳过）。
- 发布完成后，演示地址为：`https://yfeiwu.github.io/seg-lab/`
- 也可以在 Actions 页面手动触发 `workflow_dispatch` 重新部署。

### 页面上有什么

| 小节 | 内容 |
| --- | --- |
| 语言切换 | 顶栏「中 / EN」按钮，整站静态文案与交互反馈即时切换，并记忆到 `localStorage`（键名 `seg-lab-lang`） |
| 首屏 | 标题、主行动按钮、示例照片上叠加的三张真实实例遮罩（人 91% / 雨伞 70% / 汽车 43%）、分割结果浮卡与四项关键数字（80 类、32 张原型、3.4M 参数、0 张图上传） |
| 01 分割演示 | 上传照片或点选 8 张离线示例 → 真实推理（模型栏可在 **YOLOv8n-seg / Mask R-CNN / DeepLabV3** 间切换，同一张图重跑对比）：原图画布叠加各实例的彩色遮罩与轮廓、160×160 原生掩码预览（模型真正算出来的那块小底板）、**置信度阈值** / **IoU 阈值** / **掩码阈值** 三个滑块（掩码阈值只改遮罩胖瘦，不重跑模型）、**NMS 去重**开关（关闭后直接看到过阈值的全部候选遮罩）、**显示检测框**开关（关掉框线只看轮廓）、实例列表与画面点选联动（显示候选框编号、来自哪张网格的第几行第几列、原图坐标与遮罩像素数），以及**“模型的视力测试”**（原图 / 马赛克 32×32 / 黑白 / 模糊，重跑推理对比轮廓变化），并把一次分割拆成“缩放补边 → 双头一次前向 → 阈值与 NMS → 系数 × 原型”四步 |
| 02 核心概念 | 分类 / 检测 / 语义分割 / 实例分割四张任务卡对比（回答的问题、输出什么、示例），公式“实例分割 = 找实例 + 画遮罩”，以及四张事实卡（输出维度 `116 = 4 + 80 + 32`、原型掩码 `32 × 160 × 160`、掩码分辨率 `160 = 640 ÷ 4`、掩码阈值 `0.50`） |
| 03 掩码解剖台（暗色） | 把当前图片的真实张量拆开看：**32 张原型掩码**缩略图（整图共享的一组形状模板），选中实例的 **32 个系数**柱状图（正负两种颜色）；拖动 **k 滑杆**只用“|系数| 最大的前 k 张原型”重建遮罩，与“32 张全用”的标准答案并排对比，实时给出 **IoU 与像素面积**；另有独立的掩码阈值滑杆同时作用于两张图。点选 01 控制台里任意实例，这里会跟着切换。切到 Mask R-CNN 或 DeepLabV3 时没有原型与系数，这里换成三张说明卡，解释对应模型的掩码头或逐像素分类 |
| 04 语义 vs 实例 | 一幅“三只猫、两只狗”的示意场景，点一下在**检测框 / 语义分割 / 实例分割**三种画法间切换：检测框只画框，语义分割把同类个体合并成同一种颜色，实例分割给每个个体分配不同颜色与编号；右侧三张事实卡对比 Semantic / Instance / Panoptic |
| 05 小测 | 5 道选择题，作答即给出解释，统计答对题数并给出分档反馈 |
| 06 术语表 | 8 条初学者常见术语的可折叠解释 |

### 跨站联动 · AI 视觉三站

本页与另外两个实验室同属「AI 视觉三站」，页面最上方的深色系列条可随时互相跳转：

| 站点 | 实验室 | 回答的问题 |
| --- | --- | --- |
| [img-cls-lab](https://yfeiwu.github.io/img-cls-lab/) | 识相实验室（分类） | 它是什么 |
| [obj-det-lab](https://yfeiwu.github.io/obj-det-lab/) | 识物实验室（检测） | 它在哪里 |
| [seg-lab](https://yfeiwu.github.io/seg-lab/) | 像素实验室（分割） | 精确到像素 |

结果区底部的「同一张图，换个实验室接着看」会把当前图片一起带到目标站，并用那一站的模型重新处理：

- 示例图或已经存在于网址里的图片：通过 `?img=<绝对地址>&from=<来源站>` 传递，目标页 `fetch` 成 blob 后加载；
- 本地上传的图片：压缩为长边 ≤ 1280 的 JPEG data URL，写入 `localStorage`（键 `vision-labs:handoff`，同一浏览器、同一域名下三站共享），目标页读取后立即删除——全程不经过服务器；
- 当前语言用 `?lang=en` 随链接传递；到达后演示区上方会出现“这张图片来自 ×× 实验室”的横幅，可一键换回默认示例。

实现集中在各仓库的 `src/labs.js`（系列条高亮、接力链接拼装、上传图交接、到达横幅），`index.html` 只增加顶部系列条、到达横幅与结果区的两个接力链接。

### 目录结构

```
index.html                    单页结构（含内联 SVG 图示与 data-i18n 标注）
.github/workflows/deploy.yml  GitHub Pages 自动构建与部署
src/
  i18n.js                     中英双语词典与运行时（localStorage 记忆、语言切换事件 seg-lab:lang）
  main.js                     页面外壳（导航高亮、滚动显现）与各模块启动
  labs.js                     跨站联动（系列条高亮、同图接力链接、上传图 localStorage 交接、到达横幅）
  models.js                   模型注册表（实例 / 语义两类模式、权重、输入尺寸、补边与归一化、文案 key）
  segmenter.js                模型加载与切换、letterbox / 中心裁方预处理、YOLO 双输出解码、双阶段 RPN + RoI + 掩码头、语义逐像素解码、阈值与 NMS、渲染、示例切换与上传
  anatomy.js                  掩码解剖台（32 原型缩略图、32 系数柱、前 k 张重建与 IoU）
  compare.js                  语义 vs 实例三种模式切换与图例
  quiz.js                     小测
  utils.js                    通用工具（toast、图片读取、百分比格式化等）
  data/coco-classes.js        80 个 COCO 类别的中英文名称与配色
  data/voc-classes.js         DeepLabV3 的 21 个 VOC 类别（含背景）中英文名称与配色
  style.css                   全套样式（含响应式断点 1180 / 1040 / 980 / 860 / 760 / 560 与英文排版适配）
public/
  model/yolov8n-seg.onnx      YOLOv8n-seg 的 ONNX 导出（离线加载，13.2 MB）
  model/maskrcnn-r50v2-320.rpn.onnx   Mask R-CNN 主干 + FPN + RPN，27.4 MB
  model/maskrcnn-r50v2-320.roi.onnx   Mask R-CNN RoI 头（分类 + 回归），15.0 MB
  model/maskrcnn-r50v2-320.mask.onnx  Mask R-CNN 掩码头（每类 28×28 掩码），3.3 MB
  model/deeplabv3-mnv3-320.onnx       DeepLabV3（MobileNetV3-Large + ASPP，int8），10.7 MB
  vendor/ort/                 ONNX Runtime Web 的 wasm 与胶水脚本（离线加载，约 15 MB）
  samples/                    8 张示例照片（COCO val2017，已裁切压缩）
  hero/street-mask.png        首屏示例图上的遮罩叠加（由同一模型离线预生成）
  fonts/                      得意黑、思源黑体可变字体、Space Grotesk、Instrument Serif（全部本地化）
  favicon.svg
scripts/
  copy-public.mjs             跨平台静态资源复制脚本（构建时调用）
  qa.mjs                      Playwright 冒烟测试脚本（覆盖桌面端完整流程）
  qa-models.mjs               Playwright 模型动物园测试（三模型切换、语义列表、解剖台切换、切回复用会话）
```

字体说明：`@fontsource/*` 仅用于获取 woff2 文件，运行时全部从 `public/fonts/` 离线加载，因此没有保留为 npm 依赖。

### 模型与实现说明

模型动物园（`src/models.js`）：三个模型共用同一个控制台和同一张输入图；切换模型会重新加载对应权重并在同一张图上重跑，切回已加载过的模型直接复用内存里的会话。前两个是**实例分割**（每个物体一张独立掩码），第三个是**语义分割**（每个像素只归入一个类别）。

| 模型 | 类型 / 来源 | 参数 | 指标（COCO） | 权重 | 输入 | 浏览器实测 |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8n-seg | 实例分割 · 单阶段原型掩码 · Ultralytics | 3.4M | mask mAP 30.5 | 13.2 MB | 640 | 约 0.5–1.1 s |
| Mask R-CNN | 实例分割 · 两阶段 · TorchVision（ResNet50-FPN v2） | 46.4M | mask mAP 41.8 / box mAP 47.4 | 45.7 MB（RPN 27.4 + RoI 15.0 + 掩码头 3.3） | 320 | 首次加载并推理约 4–8 s，之后约 1.5–2 s |
| DeepLabV3 | 语义分割 · TorchVision（MobileNetV3-Large + ASPP，int8） | 11.0M | VOC mIoU 60.3 / pixel acc 91.2 | 10.7 MB | 320（中心裁方，不补边） | 约 0.3–1 s |

- Mask R-CNN：TorchVision `maskrcnn_resnet50_fpn_v2(COCO_V1)` 拆成三个 ONNX 文件。`*.rpn.onnx`（主干 + FPN + RPN，输出 `proposals`、`objectness` 与 5 个尺度的特征图 `feat0..4`）、`*.roi.onnx`（特征图 + `boxes [B,4]` → 80 类分类分数与边框回归）与 `*.mask.onnx`（特征图 + `boxes [B,4]` + `labels [B]` → `masks_out [B,1,28,28]` logits）。页面侧按 TorchVision 顺序串联：RPN 候选做类无关 NMS（IoU 0.7）→ 留 100 个 RoI → RoI 头得到保留实例 → 掩码头只对保留实例分批调用（结果按 `roi_cls` 缓存在 `maskStore`，掩码阈值变化不重跑）。
- 掩码贴回（对齐 TorchVision `paste_masks_in_image(padding=1)`）：28×28 logits 先 sigmoid，四周补 1 圈 0 成 30×30；框中心不变、宽高乘以 30/28（`MASK_SCALE = (28+2)/28`），坐标 `trunc` 成整数 `ex1..ey2`，`w = max(ex2-ex1+1, 1)`；然后在 160×160 网格上按格心采样子像素坐标做双线性插值（等价于 `align_corners=False` 的上采样），网格内落在框外的像素为 0。掩码阈值（0.10–0.90）只作用于这张网格上的二值化与统计。
- DeepLabV3：TorchVision `deeplabv3_mobilenet_v3_large(COCO_WITH_VOC_LABELS_V1)` 导出并做动态 int8 量化（fp32 约 45 MB → int8 10.7 MB）。输入 320，预处理与前两个模型不同：**中心裁成正方形后缩到 320×320，不补边**，再按 ImageNet 均值 / 标准差归一化；输出 `logits [1,21,320,320]`，页面侧把 2×2 子像素的平均 logits 取 argmax 压到 160×160 网格（每格 2 像素），按 VOC 调色板上色。
- 语义模式：没有候选框、没有 NMS、没有置信度 / IoU / 掩码阈值滑块；实例列表换成“语义类别（按像素占比）”（VOC 20 个前景类），结果区显示前景像素数与类别数，画布不响应点选；掩码解剖台换成 DeepLabV3 的说明卡。切回 YOLOv8n-seg 或切到 Mask R-CNN 即恢复实例交互。
- YOLOv8n-seg（COCO 80 类，3,404,320 参数、12.0 GFLOPs，默认模型），经 Ultralytics 以 `YOLO('yolov8n-seg.pt').export(format='onnx', imgsz=640, opset=12)` 本地导出；输入 `images [1, 3, 640, 640]`，**两个输出**：
  - `output0 [1, 116, 8400]`：每个候选框 4 个坐标（`cx, cy, w, h`）+ 80 个类别分数 + **32 个掩码系数**；
  - `output1 [1, 32, 160, 160]`：32 张共享原型掩码的原始值（logits，有正有负，**没有**在模型输出端再过 sigmoid）。
- YOLOv8n-seg 预处理：letterbox——等比缩放到长边 640，空出的地方用灰色 `#727272` 补齐或按模型补边，再除以 255（YOLOv8n-seg）或按 ImageNet 均值 / 标准差归一化（Mask R-CNN，320，均值色 `[124,116,104]` 补边），写成 Float32 NCHW `[1, 3, S, S]`；变换参数（`scale, padX, padY`）保留下来用于把框和遮罩映射回原图坐标。“视力测试”的三种变体（32×32 马赛克、灰度、模糊）都在这一步用 canvas 预先处理。
- YOLOv8n-seg 解码：8400 个 anchor 各自取 80 类里分数最高的一类 → 置信度阈值过滤 → 按分数降序 → 类内贪心 NMS（与已保留同类框 `IoU > 阈值` 即抑制，NMS 开启时最多保留 60 个实例；关闭时直接展示过阈值的前 80 个候选框）。
- YOLOv8n-seg 掩码合成（和 Ultralytics 的 `process_mask` 一致）：对每个保留实例取它的 32 个系数，与 32 张原型逐像素加权求和，**只做一次 sigmoid** 得到 25600 个像素得分（`composeMask(coeffs, protos, indices)`，第三个参数可只取部分原型，解剖台的前 k 重建就靠它）；按检测框在 160×160 上裁剪、按掩码阈值（默认 0.50）二值化，画到 160×160 离屏画布再把整块 `drawImage` 放大贴回原图坐标。前 48 个实例会合成完整掩码（结果按 anchor 缓存在 `maskCache`，阈值变化时只重新二值化），其余候选只画框，以控制耗时。
- 160×160 的来源：原型分支输出步长为 4，`640 ÷ 4 = 160`；160×160 的一个像素对应原图 `4 / letterbox.scale` 个像素，列表里的遮罩面积占比就是按这个比例换算后除以原图面积得到的。
- 推理与后处理分离：置信度 / IoU / 掩码阈值三个滑块与 NMS、检测框两个开关只重算后处理（`computeDetections()` + `refreshAll()`），不会重跑模型（Mask R-CNN 缺少的掩码按需补算，已有的直接复用缓存；DeepLabV3 只保留掩码阈值）；切换图片或切换“视力测试”模式才会重新推理（`runInference()` 内做了忙状态与排队，避免并发推理互相覆盖）。
- 运行时：`onnxruntime-web`（v1.31，`onnxruntime-web/wasm` 入口）的 WASM 后端，`numThreads = 1`、`proxy = false`，`wasmPaths` 指向 `vendor/ort/`——单线程不需要 `SharedArrayBuffer`，所以站点在 GitHub Pages 这类没有 COOP / COEP 跨源隔离头的环境下也能直接运行。
- 双语机制：`src/i18n.js` 维护 `zh` / `en` 两套完整文案；`index.html` 通过 `data-i18n`、`data-i18n-html`、`data-i18n-attr` 标注静态节点；各模块监听 `seg-lab:lang` 事件重渲染动态文案与 canvas（不重新加载模型）。实例列表、解剖台读数与对比场景标签都随语言切换。

### 测试

```bash
npm run build
npm run preview                      # 终端 A：http://127.0.0.1:4175
npm run qa                           # 终端 B：默认测 http://127.0.0.1:4175
QA_URL=http://127.0.0.1:5175/ npm run qa   # 也可以测 dev 服务器
```

`scripts/qa-models.mjs`（`node scripts/qa-models.mjs`，同样需要先启动 preview）另外覆盖模型动物园 17 项：三模型切换、RPN / RoI 统计与文案、Mask R-CNN 掩码头与掩码阈值不重跑、点选来源、DeepLabV3 语义列表与类别图、点击不选实例、解剖台说明卡切换、切回 YOLOv8n-seg 复用解码器、中英同步与零报错。

`scripts/qa.mjs` 用 Playwright 真实打开页面，检查 23 项：模型加载与首次分割推理、实例数量与遮罩面积、原生掩码预览、8 张示例图、置信度阈值只减不增、掩码阈值改变面积、NMS 开关、检测框开关重绘画布、点选联动、示例切换、视力测试重跑、解剖台 32 原型 / 32 系数、k = 32 时 IoU = 1.000 与拉低 k 后 IoU 下降、解剖台阈值滑杆、语义 / 实例 / 检测三种模式切换、小测、中英切换、占位符替换、资源相对路径、页面零报错；截图写入 `test-results/`。首次使用需要 `npx playwright install chromium`，本机已有 Chromium 时可用 `CHROME_EXE` 指向可执行文件。

### 素材与致谢

- 模型：Ultralytics YOLOv8n-seg 权重（AGPL-3.0），仓库内 `public/model/yolov8n-seg.onnx` 为该权重的 ONNX 导出产物；Mask R-CNN 与 DeepLabV3 权重来自 TorchVision（BSD-3-Clause，`MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1`、`DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1`），仓库内为本地导出的 ONNX 产物（Mask R-CNN 拆为 RPN / RoI / 掩码头三个文件，DeepLabV3 为动态 int8）。
- 运行时：onnxruntime-web（MIT）。
- 示例照片：COCO val2017 数据集图片（仅作教学演示，原图版权归各自 Flickr 作者所有）。
- 字体：得意黑 Smiley Sans（SIL OFL）、Noto Sans SC Variable、Space Grotesk（SIL OFL）、Instrument Serif（SIL OFL）。

### 许可

- 本仓库源码以 MIT 许可发布，见 `LICENSE`。
- `public/model/yolov8n-seg.onnx` 由 Ultralytics YOLOv8n-seg 导出，该模型权重及其衍生产物受 AGPL-3.0 约束：若整体再分发本站，请遵守 AGPL-3.0，或换成你有权分发的模型权重。
- `public/model/maskrcnn-r50v2-320.*.onnx`、`public/model/deeplabv3-mnv3-320.onnx` 由 TorchVision 预训练权重（BSD-3-Clause）导出，再分发时请保留其版权与许可声明。

### 说明

- 演示的目的是帮助理解原理，不追求“分割得最准”：低阈值、关闭 NMS 或马赛克模式下出现的大片候选遮罩、漏检与误检，页面都会如实展示，这本身也是关于模型局限性的教材。
- 首次打开默认加载 YOLOv8n-seg（约 13.2 MB 模型 + 约 15 MB wasm）；切到 Mask R-CNN（约 46 MB，首次加载并推理约 4–8 秒）或 DeepLabV3（10.7 MB）时才读取对应权重。没有 GPU 时 YOLOv8n-seg 单次推理约 0.5–1 秒、Mask R-CNN 约 1.5–2 秒、DeepLabV3 约 0.3–1 秒，之后调整阈值不重新推理，即时响应。

---

## English

A single-page interactive teaching site for beginners: it demonstrates real **instance segmentation** in the browser — not just “what is in the box”, but a pixel-level outline for every single object. It starts from three real masks on the hero photo, moves to the console with adjustable thresholds and switches, then to the **Mask Anatomy** panel that breaks one mask into 32 shared prototypes and 32 coefficients, and finally to an illustrated scene that makes the difference between semantic and instance segmentation obvious. The entire site supports **Chinese / English** switching, remembered locally in the browser.

All inference runs locally in your browser (ONNX Runtime Web, with three switchable models — YOLOv8n-seg, Mask R-CNN and DeepLabV3); images are never uploaded to any server.

### Quick start

```bash
npm install
npm run dev        # local dev server at http://127.0.0.1:5175
npm run build      # build to dist/ (offline model, ONNX Runtime, fonts, samples)
npm run preview    # preview the build at http://127.0.0.1:4175
npm run qa         # smoke test (start preview first — see “Testing” below)
```

> The build script is `vite build && node scripts/copy-public.mjs`. Because `vite.config.js` sets `publicDir: false`, static assets are copied into `dist/` by a cross-platform Node script rather than POSIX `cp`; in development, the `servePublicInDev` middleware serves `public/` (and supplies MIME types for `.wasm`, `.onnx`, `.mjs`). All resources use relative paths with `base: './'`, so `dist/` works both at a domain root and under any subpath.
>
> ONNX Runtime’s glue code contains `new URL('ort-wasm-simd-threaded.wasm', import.meta.url)`, which Vite treats as an asset and emits again with a hash. At runtime the wasm is loaded from `public/vendor/ort/` instead (see `wasmPaths` in `src/segmenter.js`), so the `dropBundledOrtWasm` plugin in `vite.config.js` removes that redundant copy from the build output.

### Live demo (GitHub Pages)

`.github/workflows/deploy.yml` builds and publishes `dist/` on every push to `main` via `npm ci && npm run build`.

- Demo URL: `https://yfeiwu.github.io/seg-lab/`
- If needed, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
- You can also trigger `workflow_dispatch` manually in the Actions tab.

### What is on the page

| Section | Content |
| --- | --- |
| Language switch | 「中 / EN」 in the header toggles all UI copy and interaction feedback instantly, persisted in `localStorage` (key `seg-lab-lang`) |
| Hero | Title, primary CTA, three real instance masks overlaid on a sample photo (person 91% / umbrella 70% / car 43%), a segmentation result card, and four key numbers (80 classes, 32 prototypes, 3.4M parameters, 0 images uploaded) |
| 01 Live Demo | Upload a photo or pick one of 8 offline samples → real inference (a model bar switches between **YOLOv8n-seg / Mask R-CNN / DeepLabV3** and re-runs on the same image): coloured masks and outlines over the original image, a 160×160 native mask preview (the actual low-res board the model computes), **confidence** / **IoU** / **mask** threshold sliders (the mask threshold only thins or fattens masks without rerunning the model), an **NMS toggle** (switching it off reveals every candidate mask above the threshold), a **show boxes** toggle (boxes off, outlines only), a results list linked to the canvas (candidate index, which grid cell it came from, original-image coordinates and mask pixel count), plus the **Model Vision Test** (original / 32×32 mosaic / grayscale / blur, rerunning inference), and a four-step breakdown of one segmentation: letterbox → dual-head forward pass → thresholds & NMS → coefficients × prototypes |
| 02 Concepts | Classification / detection / semantic segmentation / instance segmentation cards (the question each answers, what it outputs, an example), the formula “instance segmentation = find instances + paint masks”, and four fact cards (output width `116 = 4 + 80 + 32`, prototype masks `32 × 160 × 160`, mask resolution `160 = 640 ÷ 4`, mask threshold `0.50`) |
| 03 Mask Anatomy (dark) | Opens up the real tensors of the current image: **32 prototype masks** as thumbnails (one set of shared shape templates for the whole image), the selected instance’s **32 coefficients** as a bar chart (positive / negative in two colours); drag the **k slider** to rebuild the mask from only the top-k prototypes by |coefficient| and compare it side by side with the “all 32” ground truth, with live **IoU and pixel area**; a separate mask-threshold slider applies to both. Selecting any instance in the 01 console switches this panel too. For Mask R-CNN or DeepLabV3 there are no prototypes or coefficients, so the panel swaps to three explanatory cards about the mask head or per-pixel classification |
| 04 Semantic vs Instance | An illustrated scene of “three cats, two dogs”: switch between **boxes / semantic / instance** — boxes only draw rectangles, semantic merges same-class individuals into one colour, instance gives every individual its own colour and id; three fact cards on the right compare Semantic / Instance / Panoptic |
| 05 Quiz | Five multiple-choice questions with instant explanations, score tracking and tiered feedback |
| 06 Glossary | Eight collapsible plain-language explanations of beginner terms |

### Cross-lab bridge · AI Vision Labs

This page is part of a three-lab computer-vision series; the dark strip at the very top links to the other two at any time:

| Site | Lab | Question |
| --- | --- | --- |
| [img-cls-lab](https://yfeiwu.github.io/img-cls-lab/) | Image classification | What is it? |
| [obj-det-lab](https://yfeiwu.github.io/obj-det-lab/) | Object detection | Where is it? |
| [seg-lab](https://yfeiwu.github.io/seg-lab/) | Instance segmentation | Which pixels? |

The "same image, another lab" links at the bottom of the result pane carry the current image across and re-run it with that lab's model:

- Sample images, or images already reachable by URL, are passed as `?img=<absolute-url>&from=<lab>`; the target page fetches them as a blob before loading.
- Locally uploaded images are compressed to a JPEG data URL (long side ≤ 1280) and written to `localStorage` (key `vision-labs:handoff`, shared by the three sites on the same origin); the target page consumes and removes it immediately — nothing is sent to a server.
- The language follows via `?lang=en`; on arrival a banner above the demo names the source lab and offers a one-click reset to the default sample.

The logic lives in each repo's `src/labs.js`; the page HTML only adds the top series strip, the arrival banner and the two bridge links.

### Project structure

```
index.html                    Single-page markup (inline SVG diagrams + data-i18n annotations)
.github/workflows/deploy.yml  GitHub Pages build & deploy workflow
src/
  i18n.js                     zh/en dictionaries and runtime (localStorage + seg-lab:lang event)
  main.js                     Page chrome (nav highlighting, scroll reveal) and module bootstrap
  labs.js                     Cross-lab bridge (series strip, same-image links, localStorage handoff, arrival banner)
  models.js                   Model registry (instance / semantic mode, weights, input size, pad and normalisation, copy keys)
  segmenter.js                Model loading and switching, letterbox / centre-crop preprocessing, YOLO dual-output decoding, two-stage RPN + RoI + mask head, per-pixel semantic decoding, thresholds, NMS, rendering, samples, upload
  anatomy.js                  Mask anatomy (32 prototype thumbnails, 32 coefficient bars, top-k reconstruction and IoU)
  compare.js                  Semantic vs instance mode switching and legend
  quiz.js                     Quiz
  utils.js                    Utilities (toast, percentage formatting, …)
  data/coco-classes.js        Names and colours for the 80 COCO classes
  data/voc-classes.js         Names and colours for DeepLabV3’s 21 VOC classes (background included)
  style.css                   Full stylesheet (responsive breakpoints + English typography)
public/
  model/yolov8n-seg.onnx      YOLOv8n-seg ONNX export (offline, 13.2 MB)
  model/maskrcnn-r50v2-320.rpn.onnx   Mask R-CNN backbone + FPN + RPN, 27.4 MB
  model/maskrcnn-r50v2-320.roi.onnx   Mask R-CNN RoI head (classification + regression), 15.0 MB
  model/maskrcnn-r50v2-320.mask.onnx  Mask R-CNN mask head (28×28 mask per class), 3.3 MB
  model/deeplabv3-mnv3-320.onnx       DeepLabV3 (MobileNetV3-Large + ASPP, int8), 10.7 MB
  vendor/ort/                 ONNX Runtime Web wasm and glue script (offline, ~15 MB)
  samples/                    8 sample photos (COCO val2017, cropped and compressed)
  hero/street-mask.png        Mask overlay on the hero photo (pre-generated offline with the same model)
  fonts/                      Smiley Sans, Noto Sans SC Variable, Space Grotesk, Instrument Serif
  favicon.svg
scripts/
  copy-public.mjs             Cross-platform static asset copy used by build
  qa.mjs                      Playwright smoke test (desktop end-to-end flow)
  qa-models.mjs               Playwright model-zoo test (model switching, semantic list, anatomy switching, cached switch-back)
```

Fonts: `@fontsource/*` is used only to obtain woff2 files; everything is loaded offline from `public/fonts/` at runtime, so these packages are not kept as npm dependencies.

### Model & implementation notes

Model zoo (`src/models.js`): the three models share one console and one input image; switching reloads the needed weights and re-runs on the same image, while switching back to an already loaded model reuses its in-memory session. The first two are **instance segmentation** (one independent mask per object); the third is **semantic segmentation** (every pixel belongs to exactly one class).

| Model | Type / source | Params | Metric (COCO) | Weights | Input | Measured in browser |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8n-seg | Instance · one-stage prototype masks · Ultralytics | 3.4M | mask mAP 30.5 | 13.2 MB | 640 | about 0.5–1.1 s |
| Mask R-CNN | Instance · two-stage · TorchVision (ResNet50-FPN v2) | 46.4M | mask mAP 41.8 / box mAP 47.4 | 45.7 MB (RPN 27.4 + RoI 15.0 + mask head 3.3) | 320 | about 4–8 s for the first load + run, 1.5–2 s afterwards |
| DeepLabV3 | Semantic · TorchVision (MobileNetV3-Large + ASPP, int8) | 11.0M | VOC mIoU 60.3 / pixel acc 91.2 | 10.7 MB | 320 (centre crop, no padding) | about 0.3–1 s |

- Mask R-CNN is TorchVision `maskrcnn_resnet50_fpn_v2(COCO_V1)` split into three ONNX files: `*.rpn.onnx` (backbone + FPN + RPN, outputs `proposals`, `objectness` and five feature scales `feat0..4`), `*.roi.onnx` (features + `boxes [B,4]` → 80 class scores and box regression) and `*.mask.onnx` (features + `boxes [B,4]` + `labels [B]` → `masks_out [B,1,28,28]` logits). The page chains them like TorchVision: class-agnostic NMS (IoU 0.7) on RPN proposals → keep 100 RoIs → RoI head yields the kept instances → the mask head is called only for those instances, in batches (cached per `roi_cls` in `maskStore`, so mask-threshold changes never re-run it).
- Mask pasting (matching TorchVision `paste_masks_in_image(padding=1)`): 28×28 logits go through sigmoid and get a one-pixel ring of zeros to become 30×30; box centre stays, width and height are scaled by 30/28 (`MASK_SCALE = (28+2)/28`), coordinates are truncated to integers `ex1..ey2` with `w = max(ex2-ex1+1, 1)`; each 160×160 grid cell centre is then sampled with bilinear interpolation at sub-cell coordinates (equivalent to `align_corners=False` upsampling), and pixels inside a grid cell but outside the box are 0. The mask-threshold slider (0.10–0.90) only binarises and measures this grid.
- DeepLabV3 is exported from TorchVision `deeplabv3_mobilenet_v3_large(COCO_WITH_VOC_LABELS_V1)` and dynamically quantised to int8 (about 45 MB fp32 → 10.7 MB int8). Input 320 with a different preprocessing: **centre-crop to a square, resize to 320×320 with no padding**, then ImageNet mean / std normalization; output `logits [1,21,320,320]`, and the page averages each 2×2 sub-pixel block, takes the argmax to pack into a 160×160 grid (two pixels per cell) and colours it with the VOC palette.
- Semantic mode: no proposals, no NMS, no confidence / IoU / mask-threshold sliders; the instance list becomes “semantic classes (by pixel share)” (the 20 VOC foreground classes), the result pane reports foreground pixels and class count, the canvas ignores clicks, and Mask Anatomy swaps to the DeepLabV3 explanation cards. Switching back to YOLOv8n-seg or to Mask R-CNN restores the instance interactions.
- YOLOv8n-seg (80 COCO classes, 3,404,320 parameters, 12.0 GFLOPs, the default model), exported locally with Ultralytics via `YOLO('yolov8n-seg.pt').export(format='onnx', imgsz=640, opset=12)`. Input `images [1, 3, 640, 640]`, **two outputs**:
  - `output0 [1, 116, 8400]`: 4 box coordinates (`cx, cy, w, h`) + 80 class scores + **32 mask coefficients** per candidate;
  - `output1 [1, 32, 160, 160]`: 32 shared prototype masks as raw values (logits, positive and negative — **no** sigmoid at the model output).
- YOLOv8n-seg preprocessing: letterbox — scale the longer side to 640, pad the rest with grey `#727272`, divide by 255 (YOLOv8n-seg) or normalize with the ImageNet mean / std (Mask R-CNN, 320, padded with the mean colour `[124,116,104]`), written as Float32 NCHW `[1, 3, S, S]`; the transform (`scale, padX, padY`) is kept so boxes and masks can be mapped back to original-image coordinates. The three Vision Test variants (32×32 mosaic, grayscale, blur) are applied on the canvas at this stage.
- YOLOv8n-seg decoding: each of the 8,400 anchors takes its highest-scoring class → confidence threshold → descending sort → per-class greedy NMS (suppress a same-class box when `IoU > threshold` with an already-kept box; at most 60 kept when NMS is on; when off, the top 80 candidates above the threshold are shown as-is).
- YOLOv8n-seg mask composition (same as Ultralytics’ `process_mask`): for each kept instance, take its 32 coefficients, take a pixel-wise weighted sum of the 32 prototypes and apply **a single sigmoid** afterwards to get 25,600 pixel scores (`composeMask(coeffs, protos, indices)` — the third argument can restrict to a subset of prototypes, which is what the anatomy top-k reconstruction uses); crop to the detection box on the 160×160 board, binarise at the mask threshold (default 0.50), draw into a 160×160 offscreen canvas and `drawImage` the whole block up to original-image coordinates. Full masks are composed for the first 48 instances (cached per anchor in `maskCache`, so threshold changes only re-binarise), the rest only get boxes to keep it fast.
- Where 160×160 comes from: the prototype branch has stride 4, `640 ÷ 4 = 160`; one 160×160 pixel covers `4 / letterbox.scale` original pixels, which is how the mask area percentage in the list is computed.
- Inference and post-processing are separated: the confidence / IoU / mask sliders and the NMS and show-boxes switches only recompute post-processing (`computeDetections()` + `refreshAll()`) without rerunning the model (Mask R-CNN computes missing masks on demand and reuses cached ones; DeepLabV3 keeps only the mask-threshold slider); switching images or Vision Test modes reruns inference (`runInference()` guards against overlapping runs so concurrent results cannot overwrite each other).
- Runtime: `onnxruntime-web` (v1.31, `onnxruntime-web/wasm` entry) on the WASM backend with `numThreads = 1` and `proxy = false`, `wasmPaths` pointing at `vendor/ort/`. Single-threaded wasm needs no `SharedArrayBuffer`, so the site runs fine on GitHub Pages without COOP / COEP headers.
- i18n: `src/i18n.js` holds complete `zh` / `en` dictionaries. `index.html` marks static nodes with `data-i18n`, `data-i18n-html` and `data-i18n-attr`; modules listen for `seg-lab:lang` to re-render dynamic copy and canvases without reloading the model. Result lists, anatomy readouts and compare-scene labels all follow the language switch.

### Testing

```bash
npm run build
npm run preview                            # terminal A: http://127.0.0.1:4175
npm run qa                                 # terminal B: tests http://127.0.0.1:4175 by default
QA_URL=http://127.0.0.1:5175/ npm run qa   # or point it at the dev server
```

`scripts/qa-models.mjs` (`node scripts/qa-models.mjs`, with preview running) adds 17 model-zoo checks: switching across the three models, RPN / RoI stats and copy, Mask R-CNN mask head and mask-threshold without re-running, selection source, DeepLabV3 semantic list and class map, clicks not selecting instances, anatomy card switching, cached switch-back to YOLOv8n-seg, Chinese/English sync and zero errors.

`scripts/qa.mjs` drives a real browser through 23 checks: model load and first segmentation, instance count and mask areas, native mask preview, 8 samples, confidence threshold is monotonic, mask threshold changes the area, NMS toggle, show-boxes toggle redraws the canvas, selection linkage, sample switching, Vision Test rerun, anatomy 32 prototypes / 32 coefficients, IoU = 1.000 at k = 32 and a drop when k is lowered, anatomy threshold slider, semantic / instance / detection switching, quiz, zh/en switch, placeholder substitution, relative asset paths, and zero page errors; screenshots go to `test-results/`. Run `npx playwright install chromium` first, or point `CHROME_EXE` at a local Chromium/Chrome executable.

### Credits

- Models: Ultralytics YOLOv8n-seg weights (AGPL-3.0), with `public/model/yolov8n-seg.onnx` as their ONNX export; Mask R-CNN and DeepLabV3 weights come from TorchVision (BSD-3-Clause, `MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1`, `DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1`), shipped here as locally exported ONNX files (Mask R-CNN split into RPN / RoI / mask head, DeepLabV3 dynamically quantised to int8).
- Runtime: onnxruntime-web (MIT).
- Sample photos: COCO val2017 images, for teaching purposes only; original photos remain copyright of their respective Flickr authors.
- Fonts: Smiley Sans / 得意黑 (SIL OFL), Noto Sans SC Variable, Space Grotesk (SIL OFL), Instrument Serif (SIL OFL).

### License

- The source code in this repository is released under the MIT License (see `LICENSE`).
- `public/model/yolov8n-seg.onnx` is exported from Ultralytics YOLOv8n-seg, whose weights and derivatives are subject to AGPL-3.0: if you redistribute the whole site, comply with AGPL-3.0 or substitute model weights you are entitled to redistribute.
- `public/model/maskrcnn-r50v2-320.*.onnx` and `public/model/deeplabv3-mnv3-320.onnx` are exported from TorchVision pretrained weights (BSD-3-Clause); keep their copyright and licence notices when redistributing.

### Note

- This demo is built for understanding, not for maximum accuracy: the wall of candidate masks at low thresholds, with NMS off, or under the mosaic mode, along with misses and false positives, is shown as-is — a useful lesson about model limitations.
- The first load uses YOLOv8n-seg (about 13.2 MB of model plus 15 MB of wasm); Mask R-CNN (about 46 MB, roughly 4–8 s for the first load + run) or DeepLabV3 (10.7 MB) weights are only downloaded when you switch to them. Without a GPU, one YOLOv8n-seg run takes about 0.5–1 s, Mask R-CNN about 1.5–2 s and DeepLabV3 about 0.3–1 s; after that, threshold changes are instant because the model is not rerun.
