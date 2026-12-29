export const DEFAULT_ATTACHMENT_RULES = {
  max_files_per_message: 5,
  categories: {
    image: { label: '图片', extensions: ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'], max_bytes: 20 * 1024 * 1024, max_mb: 20 },
    document: { label: '文档', extensions: ['.pdf', '.docx', '.txt', '.md', '.html', '.htm'], max_bytes: 30 * 1024 * 1024, max_mb: 30 },
    audio: { label: '音频', extensions: ['.mp3', '.wav', '.m4a', '.ogg', '.flac'], max_bytes: 50 * 1024 * 1024, max_mb: 50 },
    video: { label: '视频', extensions: ['.mp4', '.mov', '.webm', '.mkv'], max_bytes: 100 * 1024 * 1024, max_mb: 100 }
  },
  kb_upload: {
    extensions: ['.pdf', '.html', '.htm', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'],
    max_bytes: 30 * 1024 * 1024,
    max_mb: 30,
    max_files_per_batch: 1
  }
}

export function fileExtension(name) {
  const s = String(name || '')
  const i = s.lastIndexOf('.')
  return i >= 0 ? s.slice(i).toLowerCase() : ''
}

export function inferAttachmentCategory(name, rules = DEFAULT_ATTACHMENT_RULES) {
  const ext = fileExtension(name)
  for (const [category, spec] of Object.entries(rules.categories || {})) {
    if ((spec.extensions || []).includes(ext)) return category
  }
  return ''
}

export function formatBytes(bytes) {
  if (!Number.isFinite(Number(bytes))) return '-'
  const n = Number(bytes)
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 / 1024).toFixed(2)} MB`
}

/** 前端选择阶段预检；后端仍逐文件复核格式、容器头、非空与大小。 */
export function validateChatFiles(files, existingCount = 0, rules = DEFAULT_ATTACHMENT_RULES) {
  const list = Array.from(files || [])
  const accepted = []
  const errors = []
  const maxCount = Number(rules.max_files_per_message) || 5
  list.forEach((file) => {
    if (existingCount + accepted.length >= maxCount) {
      errors.push({ file, code: 'COUNT_LIMIT', reason: `单次最多 ${maxCount} 个附件，「${file.name}」未加入` })
      return
    }
    const category = inferAttachmentCategory(file.name, rules)
    if (!category) {
      errors.push({ file, code: 'TYPE_UNSUPPORTED', reason: `「${file.name}」格式不支持` })
      return
    }
    const spec = rules.categories[category]
    if (!file.size) {
      errors.push({ file, code: 'EMPTY', reason: `「${file.name}」是空文件` })
      return
    }
    if (file.size > spec.max_bytes) {
      errors.push({ file, code: 'SIZE_LIMIT', reason: `「${file.name}」超过${spec.label} ${spec.max_mb}MB 上限` })
      return
    }
    accepted.push({ file, category })
  })
  return { accepted, errors }
}
