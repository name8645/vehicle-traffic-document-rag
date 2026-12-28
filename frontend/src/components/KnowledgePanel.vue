<template>
  <div class="kb-panel">
    <div class="kb-inner">
      <el-row :gutter="16" class="stat-row">
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">清单收录文档</div><div class="stat-num">{{ documents.length }}</div></el-card></el-col>
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">向量索引块数</div><div class="stat-num">{{ indexCounts.vector || 0 }}</div></el-card></el-col>
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">关键词索引块数</div><div class="stat-num">{{ indexCounts.bm25 || 0 }}</div></el-card></el-col>
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">总页数（清单口径）</div><div class="stat-num">{{ totalPages }}</div></el-card></el-col>
      </el-row>

      <el-card shadow="never" class="mb-card">
        <template #header>
          <div class="card-head">
            <span class="card-title">上传新文档入库</span>
            <span class="card-sub">支持 PDF / HTML / 图片（PNG、JPG、WebP、BMP、TIFF），单文件 ≤ 30MB；保留原有知识块并全量重建索引</span>
          </div>
        </template>
        <el-form label-width="110px" label-position="left">
          <el-form-item label="选择文件">
            <div class="file-picker">
              <input
                type="file"
                ref="fileInputRef"
                accept=".pdf,.html,.htm,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
                class="native-file"
                @change="onFileChange"
              />
              <div v-if="selectedFile" class="file-chip">
                <span class="file-name">{{ selectedFile.name }}</span>
                <span class="muted-text">{{ formatSize(selectedFile.size) }} · {{ autoTypeHint }}</span>
                <el-button link size="small" @click="clearFile">移除</el-button>
              </div>
            </div>
          </el-form-item>
          <el-row :gutter="12">
            <el-col :xs="24" :sm="12">
              <el-form-item label="文档标题">
                <el-input v-model="uploadTitle" placeholder="可选，默认取文件名" clearable />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :sm="12">
              <el-form-item label="文档类型">
                <el-select v-model="uploadType" style="width:100%" placeholder="自动识别（默认）">
                  <el-option v-for="opt in typeOptions" :key="opt.value" :label="opt.label" :value="opt.value" />
                </el-select>
              </el-form-item>
            </el-col>
          </el-row>
          <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap">
            <el-button type="primary" color="#111827" :loading="uploading" :disabled="uploading" @click="startUpload">
              {{ uploading ? '上传并重建索引中…' : '上传并重建索引' }}
            </el-button>
            <span class="muted-text">重建向量索引约需 1–3 分钟（扫描件 / 图片 OCR 更久），期间请勿关闭服务。</span>
          </div>
        </el-form>

        <div v-if="showProgress" style="margin-top:16px">
          <div class="job-head">
            <span>任务状态：{{ stageText }}（任务号 {{ job.job_id }}）</span>
            <el-tag size="small" :type="jobStatusType" effect="plain">{{ statusLabel(job.status) }}</el-tag>
          </div>
          <el-progress
            :percentage="progressPct"
            :status="job.status === 'failed' ? 'exception' : job.status === 'done' ? 'success' : undefined"
          />
          <div class="muted-text" style="margin-top:6px">
            已处理文档 {{ job.processed || 0 }}/{{ job.total || 0 }}
            · 当前知识块总数 {{ job.chunk_count || '-' }}
            <template v-if="job.message"> · {{ job.message }}</template>
          </div>
          <el-alert v-if="job.errors && job.errors.length" type="error" :closable="false" style="margin-top:8px">
            <div v-for="(e, i) in job.errors" :key="i">{{ e }}</div>
          </el-alert>
        </div>
      </el-card>

      <el-card shadow="never">
        <template #header>
          <div class="card-head">
            <span class="card-title">知识库文档清单 <span class="card-sub">显示 {{ filteredDocs.length }} / {{ documents.length }} 份（含用户上传文档）</span></span>
            <el-input v-model="keyword" placeholder="搜索文档标题 / 机构 / 编号…" clearable style="width:280px" :prefix-icon="Search" />
          </div>
        </template>
        <el-table :data="filteredDocs" stripe style="width:100%" :header-cell-style="{ background:'#fff', color:'#111827', borderBottom:'2px solid #111827', fontWeight:'700' }">
          <el-table-column type="index" label="序号" width="64" />
          <el-table-column label="文档标题" min-width="280">
            <template #default="{ row }">
              <div style="font-weight:700">{{ row.title }}</div>
              <div class="muted-text">{{ row.doc_id }}</div>
            </template>
          </el-table-column>
          <el-table-column label="类型 / 模态" width="130">
            <template #default="{ row }">
              <el-tag size="small" effect="plain">{{ typeLabel(row.type) }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column prop="pages" label="页数" width="80" />
          <el-table-column label="来源机构" min-width="180" show-overflow-tooltip>
            <template #default="{ row }">
              {{ row.source_org || (String(row.doc_id || '').startsWith('uploads__') ? '用户上传' : '-') }}
            </template>
          </el-table-column>
          <el-table-column prop="purpose" label="用途说明" min-width="300" show-overflow-tooltip />
        </el-table>
      </el-card>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Search } from '@element-plus/icons-vue'
import { extractErrMsg, fetchIngestJob } from '../api'

const props = defineProps({
  documents: { type: Array, default: () => [] },
  indexCounts: { type: Object, default: () => ({}) }
})
const emit = defineEmits(['refresh'])

const keyword = ref('')
const uploadTitle = ref('')
const uploadType = ref('')
const fileInputRef = ref(null)
const selectedFile = ref(null)
const uploading = ref(false)
const showProgress = ref(false)
const job = ref({ status: 'queued', stage: 'queued', message: '', processed: 0, total: 0, chunk_count: 0, errors: [] })
let pollTimer = null
let pollStartedAt = 0

const IMAGE_EXTS = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff']
const typeMap = { text: '文本 PDF', scan: '扫描 / 图片 OCR', table: '网页表格', web: '网页正文' }
const typeLabel = t => typeMap[t] || t

function fileExt(name) {
  const i = String(name || '').lastIndexOf('.')
  return i >= 0 ? String(name).slice(i).toLowerCase() : ''
}

const typeOptions = computed(() => {
  if (!selectedFile.value) {
    return [
      { label: '自动识别（默认）', value: '' },
      { label: '文本 PDF', value: 'text' },
      { label: '扫描件 / 图片（OCR 识别）', value: 'scan' },
      { label: '网页表格', value: 'table' },
      { label: '网页正文', value: 'web' }
    ]
  }
  const ext = fileExt(selectedFile.value.name)
  if (ext === '.pdf') {
    return [
      { label: '自动识别（默认）', value: '' },
      { label: '文本 PDF', value: 'text' },
      { label: '扫描件（OCR 识别）', value: 'scan' }
    ]
  }
  if (ext === '.html' || ext === '.htm') {
    return [
      { label: '自动识别（默认）', value: '' },
      { label: '网页表格', value: 'table' },
      { label: '网页正文', value: 'web' }
    ]
  }
  return [
    { label: '自动识别（默认）', value: '' },
    { label: '图片（OCR 识别）', value: 'scan' }
  ]
})

const autoTypeHint = computed(() => {
  if (!selectedFile.value) return ''
  const ext = fileExt(selectedFile.value.name)
  if (ext === '.pdf') return '自动识别文本 / 扫描件'
  if (ext === '.html' || ext === '.htm') return '自动识别表格 / 网页正文'
  if (IMAGE_EXTS.includes(ext)) return '自动按图片 OCR 入库'
  return ''
})

watch(selectedFile, () => {
  const allowed = typeOptions.value.map(o => o.value)
  if (!allowed.includes(uploadType.value)) uploadType.value = ''
})

const filteredDocs = computed(() => {
  const kw = keyword.value.trim().toLowerCase()
  if (!kw) return props.documents
  return props.documents.filter(d => `${d.title} ${d.source_org} ${d.doc_id} ${d.purpose}`.toLowerCase().includes(kw))
})
const totalPages = computed(() => props.documents.reduce((s, d) => s + (d.pages || 0), 0))

const stageText = computed(() => {
  const stageMap = {
    queued: '排队等待中',
    parse: '正在解析、清洗与切分文档',
    vector_index: '正在重建向量索引',
    bm25_index: '正在重建关键词索引',
    done: '入库完成',
    failed: '入库失败'
  }
  const j = job.value
  if (j.status === 'done') return stageMap.done
  if (j.status === 'failed') return stageMap.failed
  return stageMap[j.stage] || stageMap[j.status] || j.status
})

const jobStatusType = computed(() => ({
  queued: 'info', running: 'warning', done: 'success', failed: 'danger'
})[job.value.status] || 'info')

const progressPct = computed(() => {
  const j = job.value
  if (j.status === 'done' || j.status === 'failed') return 100
  if (j.stage === 'vector_index') return 85
  if (j.stage === 'bm25_index') return 94
  if (j.stage === 'parse') {
    if (!j.total) return 12
    return Math.min(75, Math.max(12, Math.round((j.processed / j.total) * 65) + 10))
  }
  return 5
})

function statusLabel(st) {
  return { queued: '排队中', running: '执行中', done: '入库完成', failed: '入库失败' }[st] || st
}

function formatSize(bytes) {
  if (!bytes && bytes !== 0) return '-'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

function onFileChange(e) {
  selectedFile.value = e.target.files && e.target.files[0] ? e.target.files[0] : null
}

function clearFile() {
  selectedFile.value = null
  uploadType.value = ''
  if (fileInputRef.value) fileInputRef.value.value = ''
}

async function startUpload() {
  const file = selectedFile.value
  if (!file) { ElMessage.warning('请先选择要上传的 PDF、HTML 或图片文件'); return }
  if (file.size > 30 * 1024 * 1024) { ElMessage.warning('文件超过 30MB 限制'); return }

  const fd = new FormData()
  fd.append('file', file)
  if (uploadTitle.value.trim()) fd.append('title', uploadTitle.value.trim())
  if (uploadType.value) fd.append('doc_type', uploadType.value)

  uploading.value = true
  showProgress.value = true
  job.value = { status: 'queued', stage: 'queued', message: '正在上传文件…', processed: 0, total: 1, chunk_count: 0, errors: [] }
  try {
    const r = await fetch('/ingest/upload', { method: 'POST', body: fd })
    const j = await r.json().catch(() => null)
    if (!r.ok) throw new Error(extractErrMsg(j, r.status))
    job.value = j
    pollStartedAt = Date.now()
    poll(j.job_id)
  } catch (e) {
    uploading.value = false
    job.value = { ...job.value, status: 'failed', stage: 'failed', message: '上传失败', errors: [e.message || String(e)] }
    ElMessage.error('上传失败：' + (e.message || e))
  }
}

function stopPoll() {
  if (pollTimer) { clearTimeout(pollTimer); pollTimer = null }
}

function poll(jobId) {
  stopPoll()
  pollTimer = setTimeout(async () => {
    try {
      const j = await fetchIngestJob(jobId)
      job.value = j
      if (j.status === 'done') {
        uploading.value = false
        stopPoll()
        ElMessage.success('新文档入库成功，索引已重建！')
        clearFile()
        uploadTitle.value = ''
        emit('refresh')
        return
      }
      if (j.status === 'failed') {
        uploading.value = false
        stopPoll()
        ElMessage.error('入库失败，请查看错误明细')
        return
      }
      if (Date.now() - pollStartedAt > 15 * 60 * 1000) {
        uploading.value = false
        stopPoll()
        job.value = { ...j, status: 'failed', errors: [...(j.errors || []), '任务超过 15 分钟未完成，已停止轮询'] }
        ElMessage.error('入库任务超时，请检查服务日志')
        return
      }
      poll(jobId)
    } catch (e) {
      uploading.value = false
      stopPoll()
      ElMessage.error('查询任务进度失败：' + (e.message || e))
    }
  }, 2000)
}

onUnmounted(stopPoll)
</script>

<style scoped>
.kb-panel { height: calc(100vh - 60px); overflow-y: auto; padding: 24px 32px 40px; background: #f5f6f8; }
.kb-inner { max-width: 1200px; margin: 0 auto; }
.stat-row { margin-bottom: 16px; }
.stat-label { font-size: 12px; color: #6b7280; }
.stat-num { font-size: 28px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.mb-card { margin-bottom: 18px; }
.card-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
.card-title { font-size: 15px; font-weight: 700; }
.card-sub { font-size: 12px; color: #6b7280; font-weight: 400; margin-left: 8px; }
.muted-text { font-size: 12px; color: #6b7280; }
.native-file { padding: 8px; border: 1px dashed #d1d5db; border-radius: 6px; background: #fafafa; width: 100%; max-width: 460px; }
.file-picker { width: 100%; }
.file-chip { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 8px; font-size: 13px; }
.file-name { font-weight: 600; color: #111827; word-break: break-all; }
.job-head { display: flex; justify-content: space-between; align-items: center; font-size: 13px; font-weight: 600; margin-bottom: 6px; gap: 8px; }
</style>
