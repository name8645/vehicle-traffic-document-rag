<template>
  <div class="attachment-composer" :class="{ 'drop-active': dropActive }" data-testid="attachment-composer">
    <input
      ref="chatFileInputRef"
      type="file"
      multiple
      :accept="chatAccept"
      class="native-file-hidden"
      data-testid="chat-file-input"
      @change="onChatInputChange"
    />
    <input
      ref="kbFileInputRef"
      type="file"
      :accept="kbAccept"
      class="native-file-hidden"
      data-testid="kb-file-input"
      @change="onKbInputChange"
    />

    <div class="upload-toolbar">
      <div class="upload-mode-switch" role="group" aria-label="附件处理方式">
        <button
          type="button"
          class="mode-btn"
          :class="{ active: mode === 'chat' }"
          :aria-pressed="mode === 'chat'"
          data-testid="mode-chat"
          @click="mode = 'chat'"
        >随问题附带</button>
        <button
          type="button"
          class="mode-btn"
          :class="{ active: mode === 'kb' }"
          :aria-pressed="mode === 'kb'"
          data-testid="mode-kb"
          @click="mode = 'kb'"
        >上传并入库</button>
      </div>

      <template v-if="mode === 'chat'">
        <el-button size="small" :icon="Paperclip" data-testid="pick-chat-files" @click="chatFileInputRef?.click()">添加附件</el-button>
        <span class="upload-brief">图片 / 文档 / 音频 / 视频 · ≤{{ rules.max_files_per_message }} 个</span>
      </template>
      <template v-else>
        <el-button size="small" :icon="FolderAdd" data-testid="pick-kb-file" @click="kbFileInputRef?.click()">选择入库文件</el-button>
        <span class="upload-brief">PDF / HTML / 图片 · ≤30MB</span>
      </template>

      <el-button
        link
        size="small"
        class="limits-toggle"
        data-testid="toggle-limits"
        :aria-expanded="showLimits"
        @click="showLimits = !showLimits"
      >{{ showLimits ? '收起限制说明' : '格式与限制说明' }}</el-button>
    </div>

    <div v-if="showLimits" class="limits-panel" data-testid="attachment-limits">
      <div><b>图片 ≤20MB：</b>{{ rules.categories.image.extensions.join(' / ') }}（OCR 提取文字）</div>
      <div><b>文档 ≤30MB：</b>{{ rules.categories.document.extensions.join(' / ') }}（正文提取；PDF 最多 200 页，扫描件前 8 页 OCR）</div>
      <div><b>音频 ≤50MB：</b>{{ rules.categories.audio.extensions.join(' / ') }}（≤30 分钟；默认传元数据，配置本地语音模型后传转写）</div>
      <div><b>视频 ≤100MB：</b>{{ rules.categories.video.extensions.join(' / ') }}（≤10 分钟；抽最多 4 个关键帧做 OCR）</div>
      <div class="limit-rule-line">
        <b>触发与数量：</b>点击「添加附件」多选、拖入输入框或粘贴截图；单次最多 {{ rules.max_files_per_message }} 个，单文件名 ≤{{ rules.max_filename_chars }} 字符。前后端同时校验扩展名、真实容器头、非空与大小。
      </div>
      <div class="limit-rule-line">
        <b>数据衔接：</b>「随问题附带」上传到 <code>/api/attachments</code>，就绪后通过 <code>/chat.attachment_ids</code> 传本轮上下文，不改全局知识库；「上传并入库」走原 <code>/ingest/upload</code> 并全量重建索引。
      </div>
    </div>

    <el-alert
      v-if="notice"
      :type="notice.type"
      :title="notice.text"
      show-icon
      :closable="true"
      class="composer-notice"
      data-testid="upload-notice"
      @close="notice = null"
    />

    <div v-if="mode === 'kb'" class="kb-inline" data-testid="kb-upload-panel">
      <div v-if="kbFile" class="kb-selected-file">
        <span class="kb-file-name">{{ kbFile.name }}</span>
        <span class="upload-brief">{{ formatBytes(kbFile.size) }}</span>
        <el-button v-if="!kbUploading" link size="small" data-testid="remove-kb-file" @click="clearKbFile">移除</el-button>
      </div>
      <div class="kb-inline-fields">
        <el-input v-model="uploadTitle" size="small" placeholder="文档标题（可选，默认取文件名）" :disabled="kbUploading" />
        <el-select v-model="uploadType" size="small" :disabled="kbUploading" aria-label="入库文档类型">
          <el-option v-for="opt in kbTypeOptions" :key="opt.value" :label="opt.label" :value="opt.value" />
        </el-select>
      </div>
      <div class="kb-inline-actions">
        <el-button type="primary" color="#111827" size="small" :loading="kbUploading" :disabled="kbUploading || !kbFile" data-testid="start-kb-upload" @click="startKbUpload">
          {{ kbUploading ? '上传并重建索引中…' : '上传并重建索引' }}
        </el-button>
        <el-button v-if="kbJob && kbJob.status === 'failed' && kbFile && !kbUploading" size="small" data-testid="retry-kb-upload" @click="startKbUpload">重试入库</el-button>
        <el-button v-if="showKbProgress && !kbUploading" link size="small" @click="dismissKbProgress">收起状态</el-button>
      </div>
      <div v-if="showKbProgress" class="kb-job-progress" data-testid="kb-job-progress">
        <div class="kb-job-head">
          <span>{{ kbStageText }}（任务号 {{ kbJob.job_id || '-' }}）</span>
          <el-tag size="small" :type="kbStatusType" effect="plain">{{ kbStatusLabel(kbJob.status) }}</el-tag>
        </div>
        <el-progress :percentage="kbProgressPct" :status="kbJob.status === 'failed' ? 'exception' : kbJob.status === 'done' ? 'success' : undefined" />
        <div class="upload-brief">已处理 {{ kbJob.processed || 0 }}/{{ kbJob.total || 0 }} · 知识块 {{ kbJob.chunk_count || '-' }}<template v-if="kbJob.message"> · {{ kbJob.message }}</template></div>
        <div v-if="kbJob.errors && kbJob.errors.length" class="att-error">{{ kbJob.errors.join('；') }}</div>
      </div>
    </div>

    <div v-if="items.length" class="attachment-list" data-testid="attachment-list">
      <div
        v-for="item in items"
        :key="item.localId"
        class="attachment-item"
        :data-status="item.status"
        data-testid="attachment-item"
      >
        <img
          v-if="item.previewUrl"
          :src="item.previewUrl"
          :alt="item.file.name"
          class="att-thumb"
        />
        <div v-else class="att-type-badge">{{ categoryBadge(item.category) }}</div>

        <div class="att-main">
          <div class="att-head">
            <span class="att-name" :title="item.file.name">{{ item.file.name }}</span>
            <span class="upload-brief">{{ formatBytes(item.size) }}</span>
            <el-tag size="small" :type="statusTagType(item.status)" effect="plain">{{ itemStatusLabel(item) }}</el-tag>
          </div>

          <el-progress
            v-if="item.status === 'uploading' || item.status === 'processing'"
            :percentage="item.status === 'processing' ? (item.progress || 5) : 20"
            :show-text="false"
            :striped="item.status === 'uploading'"
            :striped-flow="item.status === 'uploading'"
            :duration="12"
          />

          <div v-if="item.status === 'ready' && item.info" class="att-detail" data-testid="attachment-success-detail">
            <span v-if="item.info.text_chars">已提取 {{ item.info.text_chars }} 字，发送时随问题注入</span>
            <span v-else>已就绪（无正文文本，仅传元数据）</span>
            <span v-if="item.info.warning" class="att-warning">{{ item.info.warning }}</span>
          </div>
          <div v-if="item.status === 'failed' && item.error" class="att-error" data-testid="attachment-error">{{ item.error }}</div>
        </div>

        <div class="att-actions">
          <el-button v-if="item.status === 'failed'" link size="small" type="primary" :data-testid="`retry-att-${item.localId}`" @click="retryItem(item)">重试</el-button>
          <el-button link size="small" :data-testid="`remove-att-${item.localId}`" @click="removeItem(item)">移除</el-button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, computed, watch, onMounted, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Paperclip, FolderAdd } from '@element-plus/icons-vue'
import {
  DEFAULT_ATTACHMENT_RULES,
  fileExtension,
  formatBytes,
  validateChatFiles
} from '../attachmentRules'
import {
  deleteChatAttachment,
  fetchAttachmentLimits,
  fetchChatAttachment,
  fetchIngestJob,
  retryChatAttachment,
  uploadChatAttachment,
  uploadKnowledgeFile
} from '../api'

const emit = defineEmits(['kb-ingested'])

const mode = ref('chat')
const showLimits = ref(false)
const dropActive = ref(false)
const notice = ref(null)
const rules = ref(DEFAULT_ATTACHMENT_RULES)
const items = ref([])
const chatFileInputRef = ref(null)
const kbFileInputRef = ref(null)
let localSeq = 0

const chatAccept = computed(() =>
  Object.values(rules.value.categories || {}).flatMap(s => s.extensions || []).join(',')
)
const kbAccept = computed(() => (rules.value.kb_upload?.extensions || []).join(','))

function categoryBadge(category) {
  return { image: '图', document: '文', audio: '音', video: '视' }[category] || '件'
}

function statusTagType(status) {
  return { uploading: 'info', processing: 'warning', ready: 'success', failed: 'danger' }[status] || 'info'
}

function itemStatusLabel(item) {
  if (item.status === 'uploading') return '上传中'
  if (item.status === 'processing') return `解析中 ${item.progress || 0}%`
  if (item.status === 'ready') return '成功'
  return '失败'
}

function showNotice(type, text) {
  notice.value = { type, text: String(text || '') }
}

function makeItem(file, category) {
  return {
    localId: ++localSeq,
    file,
    size: file.size,
    category,
    attachmentId: '',
    status: 'uploading',
    progress: 0,
    info: null,
    error: '',
    previewUrl: category === 'image' ? URL.createObjectURL(file) : '',
    controller: null,
    pollTimer: null,
    pollStartedAt: 0,
    removed: false
  }
}

async function startUploadItem(item) {
  clearItemTimer(item)
  if (item.controller) item.controller.abort()
  item.controller = new AbortController()
  item.removed = false
  item.status = 'uploading'
  item.progress = 5
  item.error = ''
  try {
    const data = await uploadChatAttachment(item.file, item.controller.signal)
    if (item.removed) {
      if (data.attachment_id) deleteChatAttachment(data.attachment_id).catch(() => {})
      return
    }
    item.attachmentId = data.attachment_id
    item.info = data
    item.progress = data.progress || 5
    if (data.status === 'ready') {
      applyReady(item, data)
    } else if (data.status === 'failed') {
      applyFailure(item, data)
    } else {
      item.status = 'processing'
      item.pollStartedAt = Date.now()
      pollItem(item)
    }
  } catch (e) {
    if (item.removed || e?.name === 'AbortError') return
    item.status = 'failed'
    item.error = `上传失败：${e.message || e}${e.status ? `（HTTP ${e.status}）` : ''}`
  }
}

function applyReady(item, data) {
  item.info = data
  item.status = 'ready'
  item.progress = 100
  item.error = ''
}

function applyFailure(item, data) {
  item.info = data
  item.status = 'failed'
  item.progress = 100
  item.error = `解析失败：${data.error_message || '未知错误'}${data.error_code ? ` [${data.error_code}]` : ''}`
}

function clearItemTimer(item) {
  if (item.pollTimer) {
    clearTimeout(item.pollTimer)
    item.pollTimer = null
  }
}

function pollItem(item) {
  clearItemTimer(item)
  if (item.removed || !item.attachmentId) return
  item.pollTimer = setTimeout(async () => {
    if (item.removed) return
    try {
      const data = await fetchChatAttachment(item.attachmentId)
      if (item.removed) return
      item.info = data
      item.progress = data.progress || 0
      if (data.status === 'ready') {
        applyReady(item, data)
        return
      }
      if (data.status === 'failed') {
        applyFailure(item, data)
        return
      }
      if (Date.now() - item.pollStartedAt > 15 * 60 * 1000) {
        item.status = 'failed'
        item.error = '附件解析超过 15 分钟未完成，已停止轮询，可尝试重试或移除'
        return
      }
      pollItem(item)
    } catch (e) {
      if (item.removed || e?.name === 'AbortError') return
      item.status = 'failed'
      item.error = `进度查询失败：${e.message || e}（可点击重试恢复查询）`
    }
  }, 1000)
}

async function retryItem(item) {
  if (!item.attachmentId) {
    await startUploadItem(item)
    return
  }
  try {
    // 先查真实状态：网络轮询断开后若服务端已就绪/仍在跑，直接恢复，不盲目触发 409 重跑
    const current = await fetchChatAttachment(item.attachmentId)
    if (current.status === 'ready') { applyReady(item, current); return }
    if (current.status === 'queued' || current.status === 'processing') {
      item.status = 'processing'
      item.error = ''
      item.pollStartedAt = Date.now()
      pollItem(item)
      return
    }
    const data = await retryChatAttachment(item.attachmentId)
    item.info = data
    item.status = 'processing'
    item.progress = data.progress || 5
    item.error = ''
    item.pollStartedAt = Date.now()
    pollItem(item)
  } catch (e) {
    item.error = `重试失败：${e.message || e}`
    ElMessage.error(item.error)
  }
}

async function removeItem(item) {
  item.removed = true
  clearItemTimer(item)
  if (item.controller) item.controller.abort()
  items.value = items.value.filter(x => x.localId !== item.localId)
  if (item.previewUrl) URL.revokeObjectURL(item.previewUrl)
  if (item.attachmentId) {
    try {
      await deleteChatAttachment(item.attachmentId)
    } catch (e) {
      showNotice('warning', `界面已移除，但服务端清理未完成（${e.message || e}），服务端过期任务会自动清理`)
    }
  }
}

function addFiles(fileList) {
  const list = Array.from(fileList || [])
  if (!list.length) return
  if (mode.value === 'kb') {
    if (list.length > 1) showNotice('warning', '知识库入库每次限 1 个文件，已取第一个文件')
    setKbFile(list[0])
    return
  }
  const { accepted, errors } = validateChatFiles(list, items.value.length, rules.value)
  if (errors.length) showNotice('warning', errors.map(e => e.reason).join('；'))
  else notice.value = null
  for (const { file, category } of accepted) {
    // 必须持有响应式代理后再异步改字段；直接改 push 前的原始对象会导致 DOM 永远停在「上传中」
    const item = reactive(makeItem(file, category))
    items.value.push(item)
    startUploadItem(item)
  }
}

function onChatInputChange(e) {
  addFiles(e.target.files)
  e.target.value = ''
}

/** 供 ChatPanel 发送前做门禁；存在上传中/解析中/失败项时拒绝把半成品静默发出。 */
function prepareForSend() {
  if (items.value.some(i => i.status === 'uploading' || i.status === 'processing')) {
    return { ok: false, message: '附件正在上传或解析中，请等待全部完成或先移除未完成附件' }
  }
  const failed = items.value.filter(i => i.status === 'failed')
  if (failed.length) {
    return { ok: false, message: `有 ${failed.length} 个附件失败，请重试或移除后再发送` }
  }
  const ready = items.value.filter(i => i.status === 'ready' && i.attachmentId)
  return {
    ok: true,
    attachmentIds: ready.map(i => i.attachmentId),
    attachments: ready.map(i => ({
      attachment_id: i.attachmentId,
      filename: i.file.name,
      category: i.category,
      size_bytes: i.size
    }))
  }
}

function consumeSentItems() {
  for (const item of items.value) {
    clearItemTimer(item)
    if (item.previewUrl) URL.revokeObjectURL(item.previewUrl)
  }
  items.value = []
  notice.value = null
}

// ---------- 知识库全局入库（自 KnowledgePanel 迁入输入框，保留原接口契约） ----------
const uploadTitle = ref('')
const uploadType = ref('')
const kbFile = ref(null)
const kbUploading = ref(false)
const showKbProgress = ref(false)
const kbJob = ref({ status: 'queued', stage: 'queued', message: '', processed: 0, total: 0, chunk_count: 0, errors: [] })
let kbPollTimer = null
let kbStartedAt = 0

const kbImageExts = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff']
const kbTypeOptions = computed(() => {
  const ext = fileExtension(kbFile.value?.name || '')
  if (ext === '.pdf') return [
    { label: '自动识别（默认）', value: '' },
    { label: '文本 PDF', value: 'text' },
    { label: '扫描件（OCR 识别）', value: 'scan' }
  ]
  if (ext === '.html' || ext === '.htm') return [
    { label: '自动识别（默认）', value: '' },
    { label: '网页表格', value: 'table' },
    { label: '网页正文', value: 'web' }
  ]
  if (kbImageExts.includes(ext)) return [{ label: '图片（OCR 识别）', value: 'scan' }, { label: '自动识别', value: '' }]
  return [{ label: '自动识别（默认）', value: '' }]
})

watch(kbFile, () => {
  const allowed = kbTypeOptions.value.map(o => o.value)
  if (!allowed.includes(uploadType.value)) uploadType.value = ''
})

function setKbFile(file) {
  if (!file) return
  const ext = fileExtension(file.name)
  const allowed = rules.value.kb_upload.extensions || []
  if (!allowed.includes(ext)) {
    showNotice('error', `知识库入库不支持 ${ext || '无扩展名'}，仅支持 PDF / HTML / 图片（纯文本、音视频请切到「随问题附带」）`)
    return
  }
  if (!file.size || file.size > rules.value.kb_upload.max_bytes) {
    showNotice('error', `入库文件大小不合法：单文件须非空且 ≤${rules.value.kb_upload.max_mb}MB`)
    return
  }
  notice.value = null
  kbFile.value = file
  kbJob.value = { status: 'queued', stage: 'queued', message: '', processed: 0, total: 0, chunk_count: 0, errors: [] }
  showKbProgress.value = false
  mode.value = 'kb'
}

function onKbInputChange(e) {
  const f = e.target.files?.[0]
  if (f) setKbFile(f)
  e.target.value = ''
}

function clearKbFile() {
  if (kbUploading.value) return
  kbFile.value = null
  uploadTitle.value = ''
  uploadType.value = ''
}

function stopKbPoll() {
  if (kbPollTimer) { clearTimeout(kbPollTimer); kbPollTimer = null }
}

function dismissKbProgress() {
  stopKbPoll()
  showKbProgress.value = false
}

const kbStageText = computed(() => {
  const s = kbJob.value.stage
  const map = {
    queued: '排队等待中', parse: '正在解析、清洗与切分', vector_index: '正在重建向量索引',
    bm25_index: '正在重建关键词索引', done: '入库完成', failed: '入库失败'
  }
  return map[s] || map[kbJob.value.status] || s
})
const kbStatusType = computed(() => ({ queued: 'info', running: 'warning', done: 'success', failed: 'danger' })[kbJob.value.status] || 'info')
const kbProgressPct = computed(() => {
  const j = kbJob.value
  if (j.status === 'done' || j.status === 'failed') return 100
  if (j.stage === 'vector_index') return 85
  if (j.stage === 'bm25_index') return 94
  if (j.stage === 'parse') return j.total ? Math.min(75, Math.max(12, Math.round(j.processed / j.total * 65) + 10)) : 12
  return 5
})
function kbStatusLabel(st) {
  return { queued: '排队中', running: '执行中', done: '入库完成', failed: '入库失败' }[st] || st
}

async function startKbUpload() {
  const file = kbFile.value
  if (!file || kbUploading.value) return
  kbUploading.value = true
  showKbProgress.value = true
  notice.value = null
  kbJob.value = { status: 'queued', stage: 'queued', message: '正在上传文件…', processed: 0, total: 1, chunk_count: 0, errors: [] }
  try {
    const fd = new FormData()
    fd.append('file', file)
    if (uploadTitle.value.trim()) fd.append('title', uploadTitle.value.trim())
    if (uploadType.value) fd.append('doc_type', uploadType.value)
    const data = await uploadKnowledgeFile(fd)
    kbJob.value = data
    kbStartedAt = Date.now()
    pollKb(data.job_id)
  } catch (e) {
    kbUploading.value = false
    kbJob.value = { ...kbJob.value, status: 'failed', stage: 'failed', message: '上传失败', errors: [e.message || String(e)] }
    showNotice('error', `入库上传失败：${e.message || e}`)
  }
}

function pollKb(jobId) {
  stopKbPoll()
  kbPollTimer = setTimeout(async () => {
    try {
      const j = await fetchIngestJob(jobId)
      kbJob.value = j
      if (j.status === 'done') {
        kbUploading.value = false
        stopKbPoll()
        kbFile.value = null
        uploadTitle.value = ''
        uploadType.value = ''
        ElMessage.success('新文档入库成功，索引已重建')
        emit('kb-ingested')
        return
      }
      if (j.status === 'failed') {
        kbUploading.value = false
        stopKbPoll()
        ElMessage.error('入库失败，请查看错误明细后重试或移除文件')
        return
      }
      if (Date.now() - kbStartedAt > 15 * 60 * 1000) {
        kbUploading.value = false
        stopKbPoll()
        kbJob.value = { ...j, status: 'failed', errors: [...(j.errors || []), '任务超过 15 分钟未完成，已停止轮询'] }
        return
      }
      pollKb(jobId)
    } catch (e) {
      kbUploading.value = false
      stopKbPoll()
      kbJob.value = { ...kbJob.value, status: 'failed', errors: [`查询进度失败：${e.message || e}`] }
    }
  }, 2000)
}

onMounted(async () => {
  try {
    const serverRules = await fetchAttachmentLimits()
    rules.value = {
      ...DEFAULT_ATTACHMENT_RULES,
      ...serverRules,
      categories: { ...DEFAULT_ATTACHMENT_RULES.categories, ...(serverRules.categories || {}) },
      kb_upload: { ...DEFAULT_ATTACHMENT_RULES.kb_upload, ...(serverRules.kb_upload || {}) }
    }
  } catch (e) {
    showNotice('warning', `限制配置拉取失败，先使用内置默认上限；附件上传时仍由服务端校验`)
  }
})

onUnmounted(() => {
  for (const item of items.value) {
    clearItemTimer(item)
    if (item.controller) item.controller.abort()
    if (item.previewUrl) URL.revokeObjectURL(item.previewUrl)
  }
  stopKbPoll()
})

defineExpose({ addFiles, prepareForSend, consumeSentItems, dropActive })
</script>

<style scoped>
.attachment-composer { margin-bottom: 6px; border-radius: 10px; }
.attachment-composer.drop-active { outline: 2px dashed #111827; outline-offset: 3px; }
.native-file-hidden { position: absolute; width: 1px; height: 1px; opacity: 0; pointer-events: none; }
.upload-toolbar { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.upload-mode-switch { display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; }
.mode-btn { border: 0; background: #fff; color: #374151; font-size: 12px; padding: 5px 10px; cursor: pointer; }
.mode-btn + .mode-btn { border-left: 1px solid #d1d5db; }
.mode-btn.active { background: #111827; color: #fff; }
.upload-brief { font-size: 12px; color: #6b7280; line-height: 1.5; }
.limits-toggle { margin-left: auto; font-size: 12px; }
.limits-panel {
  margin-top: 8px; padding: 9px 11px; border: 1px solid #e5e7eb; border-radius: 8px;
  background: #fafafa; font-size: 12px; line-height: 1.65; color: #374151;
}
.limit-rule-line { margin-top: 3px; }
.limits-panel code { background: #f3f4f6; padding: 0 4px; border-radius: 3px; font-size: 11.5px; }
.composer-notice { margin-top: 8px; padding: 6px 10px; }

.attachment-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 6px; margin-top: 8px; max-height: 210px; overflow-y: auto; }
.attachment-item { display: flex; align-items: flex-start; gap: 8px; border: 1px solid #e5e7eb; border-radius: 8px; padding: 7px 9px; background: #fff; min-width: 0; }
.attachment-item[data-status="failed"] { border-color: #ef4444; }
.attachment-item[data-status="ready"] { border-color: #9ca3af; }
.att-thumb { width: 38px; height: 38px; object-fit: cover; border-radius: 5px; border: 1px solid #e5e7eb; flex-shrink: 0; }
.att-type-badge { width: 34px; height: 34px; border-radius: 6px; background: #f3f4f6; color: #111827; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 13px; flex-shrink: 0; }
.att-main { flex: 1; min-width: 0; }
.att-head { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.att-name { font-size: 12.5px; font-weight: 700; color: #111827; max-width: 150px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.att-detail { margin-top: 4px; font-size: 11.5px; color: #374151; line-height: 1.45; }
.att-warning { display: block; color: #4b5563; margin-top: 2px; }
.att-error { margin-top: 4px; font-size: 11.5px; color: #b91c1c; line-height: 1.45; word-break: break-word; }
.att-actions { display: flex; flex-direction: column; align-items: flex-end; gap: 0; flex-shrink: 0; }
.att-actions .el-button + .el-button { margin-left: 0; }

.kb-inline { margin-top: 8px; padding: 9px 10px; border: 1px dashed #d1d5db; border-radius: 8px; background: #fcfcfd; }
.kb-selected-file { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
.kb-file-name { font-size: 12.5px; font-weight: 700; color: #111827; word-break: break-all; }
.kb-inline-fields { display: grid; grid-template-columns: 1.3fr 1fr; gap: 8px; margin-bottom: 8px; }
.kb-inline-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.kb-job-progress { margin-top: 8px; }
.kb-job-head { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 600; margin-bottom: 5px; gap: 8px; }

@media (max-width: 768px) {
  .limits-toggle { margin-left: 0; }
  .attachment-list { grid-template-columns: 1fr; }
  .kb-inline-fields { grid-template-columns: 1fr; }
}
</style>
