/**
 * 输入框宽度档位与边界。
 * 原界面唯一固定边界为 .composer-box 的 max-width: 980px（窄屏由外层宽度约束）。
 * 新增调节只在 [640, 980] 内改变实际宽度，绝不突破原有 980px 上限或移动端容器宽度。
 */
export const COMPOSER_WIDTH_MIN = 640
export const COMPOSER_WIDTH_MAX = 980

export const COMPOSER_WIDTH_MODES = {
  narrow: { label: '窄', width: 640 },
  standard: { label: '标准', width: 820 },
  wide: { label: '宽', width: 980 }
}

export function clampComposerWidth(value, min = COMPOSER_WIDTH_MIN, max = COMPOSER_WIDTH_MAX) {
  const n = Number(value)
  if (!Number.isFinite(n)) return COMPOSER_WIDTH_MODES.standard.width
  return Math.min(max, Math.max(min, Math.round(n)))
}

/** 宽窄判断与结果映射唯一入口：选“窄”必变窄，选“宽”必变宽（不翻转 isNarrow 侧栏语义）。 */
export function resolveComposerWidth(mode) {
  const key = Object.prototype.hasOwnProperty.call(COMPOSER_WIDTH_MODES, mode) ? mode : 'standard'
  return clampComposerWidth(COMPOSER_WIDTH_MODES[key].width)
}

export function isNarrowComposerWidth(width) {
  return clampComposerWidth(width) <= COMPOSER_WIDTH_MODES.narrow.width
}
