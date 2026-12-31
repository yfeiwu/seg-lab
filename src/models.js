/* --------------------------------------------------------------------------
 * 模型动物园：分割站的三个可选模型
 *   yolo    — YOLOv8n-seg：单阶段、无锚框，32 个掩码系数 × 32 张原型（实例分割）
 *   maskrcnn— Mask R-CNN：两阶段，RPN → RoIAlign → 分类 / 回归 / 掩码头（实例分割）
 *   deeplab — DeepLabV3：逐像素 21 类分类（语义分割，不区分同类个体）
 *
 * 内部统一用一张 160×160 的「掩码网格」承载每个实例的概率图，
 * protoStride = input / 160：YOLO 是 4，Mask R-CNN 与 DeepLabV3 是 2。
 * -------------------------------------------------------------------------- */
export const SEG_MODELS = [
  {
    id: 'yolov8n-seg',
    kind: 'yolo',
    mode: 'instance',
    name: 'YOLOv8n-seg',
    files: ['model/yolov8n-seg.onnx'],
    input: 640,
    pad: [114, 114, 114],
    norm: 'unit',
    params: '3.4M',
    map: '30.5',
    size: '13.8 MB',
    chipKey: 'model.chipYolo',
    tagKey: 'model.tagYolo',
    descKey: 'model.descYolo',
    seenNoteKey: 'dyn.seenNoteYolo',
    nativeTitleKey: 'demo.seenLabel',
    pipelineKey: 'yolo',
    statKeys: { raw: 'demo.statRaw', filter: 'demo.statFilter', keep: 'demo.statKeep', keepOff: 'demo.statKeepOff' },
  },
  {
    id: 'maskrcnn',
    kind: 'maskrcnn',
    mode: 'instance',
    name: 'Mask R-CNN',
    rpn: 'model/maskrcnn-r50v2-320.rpn.onnx',
    roi: 'model/maskrcnn-r50v2-320.roi.onnx',
    mask: 'model/maskrcnn-r50v2-320.mask.onnx',
    input: 320,
    pad: [124, 116, 104],
    norm: 'imagenet',
    preNmsTop: 2000,
    postNms: 100, // 送进 RoI 头的区域数（越少越快，100 与 200 的结果接近）
    params: '46.4M',
    map: '41.8',
    size: '48 MB',
    chipKey: 'model.chipMrcnn',
    tagKey: 'model.tagMrcnn',
    descKey: 'model.descMrcnn',
    seenNoteKey: 'dyn.seenNoteMrcnn',
    nativeTitleKey: 'model.nativeMrcnn',
    pipelineKey: 'maskrcnn',
    statKeys: { raw: 'model.statRpn', filter: 'model.statFilterPairs', keep: 'demo.statKeep', keepOff: 'demo.statKeepOff' },
  },
  {
    id: 'deeplabv3',
    kind: 'deeplab',
    mode: 'semantic',
    name: 'DeepLabV3',
    files: ['model/deeplabv3-mnv3-320.onnx'],
    input: 320,
    crop: 'square', // 中心裁成正方形后缩放，不补边
    pad: [124, 116, 104],
    norm: 'imagenet',
    numClasses: 21,
    params: '11.0M',
    map: '60.3',
    size: '11.3 MB',
    chipKey: 'model.chipDeeplab',
    tagKey: 'model.tagDeeplab',
    descKey: 'model.descDeeplab',
    seenNoteKey: 'dyn.seenNoteDeeplab',
    nativeTitleKey: 'model.nativeDeeplab',
    pipelineKey: 'deeplab',
    statKeys: { raw: 'model.statPixels', filter: 'model.statFg', keep: 'model.statClasses' },
  },
];

export const DEFAULT_SEG_MODEL_ID = SEG_MODELS[0].id;

export function getSegModel(id) {
  return SEG_MODELS.find((m) => m.id === id) || SEG_MODELS[0];
}
