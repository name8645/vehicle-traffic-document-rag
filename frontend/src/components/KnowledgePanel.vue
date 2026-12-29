<template>
  <div class="kb-panel">
    <div class="kb-inner">
      <el-row :gutter="16" class="stat-row">
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">清单收录文档</div><div class="stat-num">{{ documents.length }}</div></el-card></el-col>
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">向量索引块数</div><div class="stat-num">{{ indexCounts.vector || 0 }}</div></el-card></el-col>
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">关键词索引块数</div><div class="stat-num">{{ indexCounts.bm25 || 0 }}</div></el-card></el-col>
        <el-col :xs="12" :sm="6"><el-card shadow="never"><div class="stat-label">总页数（清单口径）</div><div class="stat-num">{{ totalPages }}</div></el-card></el-col>
      </el-row>

      <el-alert class="kb-entry-moved" type="info" effect="light" :closable="false" show-icon data-testid="kb-upload-moved-notice">
        <template #title>
          上传入口已迁入「智能问答」输入框：可直接随问题附带图片、文档、音视频，或切换「上传并入库」执行原全量重建索引流程。
        </template>
        <template #default>
          <el-button size="small" type="primary" color="#111827" data-testid="go-chat-upload" @click="emit('go-chat')">前往输入框上传</el-button>
        </template>
      </el-alert>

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
import { ref, computed } from 'vue'
import { Search } from '@element-plus/icons-vue'

const props = defineProps({
  documents: { type: Array, default: () => [] },
  indexCounts: { type: Object, default: () => ({}) }
})
const emit = defineEmits(['refresh', 'go-chat'])

const keyword = ref('')
const typeMap = { text: '文本 PDF', scan: '扫描 / 图片 OCR', table: '网页表格', web: '网页正文' }
const typeLabel = t => typeMap[t] || t

const filteredDocs = computed(() => {
  const kw = keyword.value.trim().toLowerCase()
  if (!kw) return props.documents
  return props.documents.filter(d => `${d.title} ${d.source_org} ${d.doc_id} ${d.purpose}`.toLowerCase().includes(kw))
})
const totalPages = computed(() => props.documents.reduce((s, d) => s + (d.pages || 0), 0))
</script>

<style scoped>
.kb-panel { height: calc(100vh - 60px); overflow-y: auto; padding: 24px 32px 40px; background: #f5f6f8; }
.kb-inner { max-width: 1200px; margin: 0 auto; }
.stat-row { margin-bottom: 16px; }
.stat-label { font-size: 12px; color: #6b7280; }
.stat-num { font-size: 28px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.kb-entry-moved { margin-bottom: 18px; border: 1px solid #e5e7eb; }
.kb-entry-moved :deep(.el-alert__content) { width: 100%; }
.card-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
.card-title { font-size: 15px; font-weight: 700; }
.card-sub { font-size: 12px; color: #6b7280; font-weight: 400; margin-left: 8px; }
.muted-text { font-size: 12px; color: #6b7280; }
</style>
