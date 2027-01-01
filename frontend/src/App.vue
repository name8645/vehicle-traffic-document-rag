<template>
  <div class="app-shell">
    <el-container class="app-layout">
      <el-aside width="300px" class="app-aside" :class="{ 'aside-open': drawerOpen }">
        <div class="brand">
          <span class="brand-badge">交管知识库 · RAG</span>
          <h1>车辆 / 交管文档知识库</h1>
          <p>条款可追溯 · 无依据拒答 · 混合检索增强问答</p>
        </div>

        <div class="side-section first-section" v-show="activeTab === 'chat'">
          <div class="side-title">
            <span>检索与生成设置</span>
            <el-button v-if="isNarrow" link size="small" @click="drawerOpen = false">收起</el-button>
          </div>
          <div class="field-block">
            <div class="field-label">检索模式</div>
            <el-select v-model="settings.config" style="width:100%">
              <el-option label="配置 C · 混合检索 + 重排（推荐）" value="C" />
              <el-option label="配置 A · 纯向量检索" value="A" />
              <el-option label="配置 B · 向量 + BM25 混合" value="B" />
              <el-option label="配置 D · 规则改写（已弃用，零增益对照）" value="D" />
            </el-select>
            <div class="field-hint">{{ cfgDesc }}</div>
          </div>

          <div class="field-row">
            <div>
              <div class="field-label">引用条数 Top-K</div>
              <el-input-number v-model="settings.topK" :min="1" :max="20" style="width:100%" controls-position="right" />
            </div>
            <div>
              <div class="field-label">城市限定</div>
              <el-select v-model="settings.city" placeholder="不限城市" clearable style="width:100%">
                <el-option v-for="c in cities" :key="c" :label="c" :value="c" />
              </el-select>
            </div>
          </div>

          <div class="switch-line">
            <span>启用查询改写</span>
            <el-switch v-model="settings.useRewrite" :disabled="settings.config === 'D'" />
          </div>
          <div class="switch-line">
            <span>流式输出（逐字生成）</span>
            <el-switch v-model="settings.stream" />
          </div>
        </div>

        <div class="side-section" v-show="activeTab === 'chat'">
          <div class="side-title">
            <span>模型服务</span>
            <el-tag size="small" effect="plain" :type="overview.llm_reachable ? 'success' : 'warning'">
              {{ overview.llm_reachable ? '当前在线' : '当前离线' }}
            </el-tag>
          </div>
          <el-radio-group v-model="providerForm.provider" class="provider-switch" @change="onProviderChange">
            <el-radio-button value="local">本地大模型</el-radio-button>
            <el-radio-button value="api">云端 API</el-radio-button>
          </el-radio-group>
          <div class="field-hint provider-desc">{{ providerDesc }}</div>

          <div class="field-block">
            <div class="field-label">接口地址 Base URL</div>
            <el-input
              v-model="providerForm.base_url"
              placeholder="http://localhost:11434/v1"
              clearable
              @input="formDirty = true"
            />
          </div>
          <div class="field-block">
            <div class="field-label">模型名称</div>
            <el-input
              v-model="providerForm.model"
              :placeholder="providerForm.provider === 'local' ? 'qwen3.5-9b' : 'gpt-4o-mini'"
              clearable
              @input="formDirty = true"
            />
          </div>
          <div class="field-block">
            <div class="field-label label-row">
              <span>API Key</span>
              <span v-if="savedProfile?.has_key" class="key-saved">已保存 {{ savedProfile.key_masked }}</span>
            </div>
            <el-input
              v-model="providerForm.api_key"
              type="password"
              show-password
              clearable
              :placeholder="apiKeyPlaceholder"
              @input="formDirty = true"
            />
          </div>
          <div class="model-actions">
            <el-button :loading="testing" :disabled="saving" @click="testProvider">测试连接</el-button>
            <el-button type="primary" color="#111827" :loading="saving" :disabled="testing" @click="saveProvider">
              保存并切换
            </el-button>
          </div>
          <el-alert
            v-if="providerResult"
            :type="providerResult.ok ? 'success' : 'error'"
            :closable="false"
            show-icon
            style="margin-top:8px"
          >
            <template #title>{{ providerResult.title }}</template>
            <div class="result-detail">{{ providerResult.detail }}</div>
          </el-alert>
          <div class="field-hint" style="margin-top:8px">
            当前生效：{{ activeLlmLabel }}。切换后生成与 LLM 判官共用新配置，问答日志记录 provider / model；API Key 仅保存本机且仅显示掩码。
          </div>
        </div>

        <div class="side-section">
          <div class="side-title">
            <span>运行状态</span>
            <el-button link size="small" :loading="statusLoading" @click="loadStatus(true)">刷新状态</el-button>
          </div>
          <div class="status-line"><span>向量索引块数</span><strong>{{ overview.index_counts?.vector ?? '-' }}</strong></div>
          <div class="status-line"><span>关键词索引块数</span><strong>{{ overview.index_counts?.bm25 ?? '-' }}</strong></div>
          <div class="status-line">
            <span>索引状态</span>
            <el-tag :type="indexState.type" size="small" effect="light">{{ indexState.label }}</el-tag>
          </div>
          <div class="status-line">
            <span>当前模型服务</span>
            <el-tag :type="overview.llm_reachable ? 'success' : 'warning'" size="small" effect="light">
              {{ overview.llm_reachable ? '在线' : '离线（将降级）' }}
            </el-tag>
          </div>
          <div class="status-line"><span>Provider / 模型</span><span class="val-text">{{ activeLlmLabel }}</span></div>
          <div class="status-line"><span>LLM 拒答判官</span><span class="val-text">{{ judgeLabel }}</span></div>
          <div v-if="statusError" class="status-error">状态刷新失败：{{ statusError }}（显示上次已知状态）</div>
          <div class="field-hint" style="margin-top:8px">
            {{ lastUpdated ? `最近刷新 ${lastUpdated}` : '正在加载运行状态…' }}
          </div>
        </div>

        <div class="side-footer">
          <el-button tag="a" href="/docs" target="_blank" style="width:100%; justify-content:space-between" plain>
            开发者接口文档（Swagger）↗
          </el-button>
          <p>提示：点击答案中的 <b>[1]</b> 编号可直接定位核对原文出处。</p>
        </div>
      </el-aside>

      <div v-if="drawerOpen && isNarrow" class="aside-mask" @click="drawerOpen = false"></div>

      <el-container>
        <el-header class="app-header" height="60px">
          <div class="header-left">
            <el-button v-if="isNarrow && activeTab === 'chat'" class="settings-btn" :icon="Setting" size="small" @click="drawerOpen = true">设置</el-button>
            <el-radio-group v-model="activeTab" size="default">
              <el-radio-button value="chat">智能问答</el-radio-button>
              <el-radio-button value="kb">知识库管理</el-radio-button>
            </el-radio-group>
            <el-tag v-if="activeTab === 'chat'" effect="plain" size="small" class="cfg-tag">{{ cfgLabel }}</el-tag>
            <el-tag v-if="activeTab === 'chat'" effect="plain" size="small" class="cfg-tag">
              {{ activeLlmLabel }}
            </el-tag>
          </div>
          <span class="header-right">基于库内法规与国标原文作答</span>
        </el-header>
        <el-main style="padding:0; overflow:hidden">
          <ChatPanel
            v-show="activeTab === 'chat'"
            :settings="settings"
            :index-count="overview.index_counts?.vector || 0"
            :llm="overview.llm"
            :llm-reachable="!!overview.llm_reachable"
            @refresh="loadStatus(true)"
          />
          <KnowledgePanel
            v-if="kbMounted"
            v-show="activeTab === 'kb'"
            :documents="overview.documents || []"
            :index-counts="overview.index_counts || {}"
            @refresh="loadStatus(true)"
            @go-chat="activeTab = 'chat'"
          />
        </el-main>
      </el-container>
    </el-container>
  </div>
</template>

<script setup>
import { ref, reactive, computed, watch, onMounted, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'
import { Setting } from '@element-plus/icons-vue'
import ChatPanel from './components/ChatPanel.vue'
import KnowledgePanel from './components/KnowledgePanel.vue'
import { fetchOverview, saveLLMConfig, testLLMConfig, providerLabel } from './api'

const activeTab = ref('chat')
const kbMounted = ref(false)
watch(activeTab, v => { if (v === 'kb') kbMounted.value = true; drawerOpen.value = false })

const drawerOpen = ref(false)
const isNarrow = ref(typeof window !== 'undefined' && window.innerWidth < 1100)
function onResize() {
  isNarrow.value = window.innerWidth < 1100
  if (!isNarrow.value) drawerOpen.value = false
}

const cities = ['北京', '南宁', '昆明', '济源', '福州', '绍兴', '深圳']
const settings = reactive({ config: 'C', topK: 5, city: '', useRewrite: false, stream: true })
const overview = ref({
  index_counts: {},
  index_ready: false,
  llm_reachable: false,
  llm_provider: 'local',
  llm_model: '',
  llm_base_url: '',
  llm: null,
  documents: []
})
const statusLoading = ref(false)
const statusError = ref('')
const lastUpdated = ref('')

const providerForm = reactive({ provider: 'local', base_url: '', model: '', api_key: '' })
const formDirty = ref(false)
const formReady = ref(false)
const testing = ref(false)
const saving = ref(false)
const providerResult = ref(null)

const cfgDesc = computed(() => ({
  A: '仅用向量余弦相似度召回，速度快，适合语义相近的口语问题。',
  B: '向量与 BM25 关键词做 RRF 融合，不跑重排模型，兼顾专有名词。',
  C: '向量与 BM25 融合召回，再用 bge-reranker 重排，默认推荐配置。',
  D: '规则改写相对 C 实测零增益（R@5/R@20 0.9398/0.9880 完全一致），已弃用并关闭默认，仅保留历史对照复现。'
})[settings.config])

const cfgLabel = computed(() => ({
  A: '纯向量检索（A）',
  B: '向量+BM25 混合（B）',
  C: '混合检索 + 重排（C）',
  D: '改写+混合+重排（D，已弃用）'
})[settings.config])

const activeLlm = computed(() => {
  const llm = overview.value.llm
  if (llm?.active) return llm.active
  return {
    provider: overview.value.llm_provider || 'local',
    model: overview.value.llm_model || '',
    base_url: overview.value.llm_base_url || ''
  }
})
const activeLlmLabel = computed(() => {
  const a = activeLlm.value
  return `${providerLabel(a.provider)} · ${a.model || '未配置'}`
})
const savedProfile = computed(() => overview.value.llm?.profiles?.[providerForm.provider] || null)

const providerDesc = computed(() => providerForm.provider === 'local'
  ? '调用本机 llama-server / Ollama 的 OpenAI 兼容接口，数据不出本机；默认 http://localhost:11434/v1。'
  : '调用任意 OpenAI 兼容云端接口，按 token 计费；需填写 API Key，仅保存在本机 data/runtime/llm_config.json。')

const apiKeyPlaceholder = computed(() => {
  if (savedProfile.value?.has_key) return `已保存 ${savedProfile.value.key_masked}，留空保持不变`
  return providerForm.provider === 'api' ? '填写 API Key（sk-...）' : '默认 ollama（llama.cpp 不校验）'
})

const indexState = computed(() => {
  if (statusLoading.value && !lastUpdated.value) return { type: 'info', label: '检测中' }
  const v = overview.value.index_counts?.vector ?? 0
  const b = overview.value.index_counts?.bm25 ?? 0
  if (!v && !b) return { type: 'warning', label: '索引为空' }
  if (v !== b) return { type: 'warning', label: '双索引不一致' }
  return { type: 'success', label: '双索引一致' }
})

const judgeLabel = computed(() => {
  const enabled = overview.value.llm?.judge_enabled
  if (enabled === undefined) return '-'
  return enabled ? '已开启（随当前模型服务）' : '已关闭'
})

function fillProviderForm(provider) {
  const prof = overview.value.llm?.profiles?.[provider] || {}
  providerForm.base_url = prof.base_url || ''
  providerForm.model = prof.model || ''
  providerForm.api_key = ''
  formDirty.value = false
}

function onProviderChange() {
  fillProviderForm(providerForm.provider)
  providerResult.value = null
}

async function loadStatus(refresh = false) {
  if (statusLoading.value && !refresh) return
  statusLoading.value = true
  try {
    const data = await fetchOverview(refresh)
    overview.value = data
    statusError.value = ''
    lastUpdated.value = new Date().toLocaleTimeString('zh-CN', { hour12: false })
    if (!formReady.value) {
      providerForm.provider = data.llm?.provider || data.llm_provider || 'local'
      fillProviderForm(providerForm.provider)
      formReady.value = true
    }
  } catch (e) {
    statusError.value = e.message || String(e)
  } finally {
    statusLoading.value = false
  }
}

function validateForm() {
  if (!providerForm.base_url.trim()) { ElMessage.warning('请填写接口地址 Base URL'); return false }
  if (!providerForm.model.trim()) { ElMessage.warning('请填写模型名称'); return false }
  if (providerForm.provider === 'api' && !providerForm.api_key.trim() && !savedProfile.value?.has_key) {
    ElMessage.warning('API 模式需要填写 API Key')
    return false
  }
  return true
}

async function testProvider() {
  if (!validateForm() || testing.value) return
  testing.value = true
  providerResult.value = null
  try {
    const res = await testLLMConfig({
      provider: providerForm.provider,
      base_url: providerForm.base_url.trim(),
      model: providerForm.model.trim(),
      api_key: providerForm.api_key.trim() || undefined
    })
    providerResult.value = {
      ok: !!res.ok,
      title: res.ok ? `连接成功（${res.latency_ms} ms）` : '连接失败',
      detail: `${res.model} @ ${res.base_url}：${res.detail}`
    }
  } catch (e) {
    providerResult.value = { ok: false, title: '连接失败', detail: e.message || String(e) }
  } finally {
    testing.value = false
  }
}

async function saveProvider() {
  if (!validateForm() || saving.value) return
  saving.value = true
  providerResult.value = null
  try {
    const res = await saveLLMConfig({
      provider: providerForm.provider,
      base_url: providerForm.base_url.trim(),
      model: providerForm.model.trim(),
      api_key: providerForm.api_key.trim() || undefined
    })
    const ok = !!res.connection?.ok
    providerResult.value = {
      ok,
      title: ok ? '已切换并连通' : '已保存，但连接检测未通过',
      detail: ok ? res.message : `${res.message}`
    }
    ElMessage[ok ? 'success' : 'warning'](ok ? res.message : '配置已保存，但当前连接失败，请检查地址/密钥')
    await loadStatus(true)
    fillProviderForm(providerForm.provider)
  } catch (e) {
    providerResult.value = { ok: false, title: '切换失败', detail: e.message || String(e) }
    ElMessage.error('切换失败：' + (e.message || e))
  } finally {
    saving.value = false
  }
}

let statusTimer = null
onMounted(() => {
  window.addEventListener('resize', onResize)
  loadStatus(false)
  statusTimer = setInterval(() => loadStatus(false), 30000)
})
onUnmounted(() => {
  window.removeEventListener('resize', onResize)
  if (statusTimer) clearInterval(statusTimer)
})
</script>

<style>
body { margin: 0; font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", system-ui, sans-serif; color: #111827; }
.app-shell, .app-layout { height: 100vh; }
.app-aside { background: #fff; border-right: 1px solid #e5e7eb; display: flex; flex-direction: column; overflow-y: auto; }
.brand { padding: 20px 20px 14px; border-bottom: 1px solid #e5e7eb; }
.brand-badge { display: inline-block; font-size: 11px; letter-spacing: 1px; padding: 2px 8px; border: 1px solid #111827; border-radius: 4px; font-weight: 600; margin-bottom: 8px; }
.brand h1 { margin: 0; font-size: 17px; font-weight: 700; }
.brand p { margin: 4px 0 0; color: #6b7280; font-size: 12px; }

.side-section { padding: 14px 20px; border-top: 1px solid #e5e7eb; }
.first-section { border-top: none; }
.side-title { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 700; letter-spacing: 1px; color: #374151; margin-bottom: 12px; }
.field-block { margin-bottom: 10px; }
.field-label { font-size: 12px; font-weight: 600; color: #374151; margin-bottom: 5px; }
.label-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.key-saved { font-size: 11px; font-weight: 400; color: #6b7280; }
.field-hint { font-size: 11px; color: #6b7280; line-height: 1.5; margin-top: 5px; }
.provider-desc { margin-bottom: 10px; }
.field-row { display: grid; grid-template-columns: 1fr 1.15fr; gap: 10px; margin-bottom: 10px; }
.switch-line { display: flex; justify-content: space-between; align-items: center; font-size: 13px; color: #374151; padding: 5px 0; }

.provider-switch { display: flex; width: 100%; margin-bottom: 4px; }
.provider-switch :deep(.el-radio-button) { flex: 1; }
.provider-switch :deep(.el-radio-button__inner) { width: 100%; }
.model-actions { display: flex; gap: 8px; margin-top: 10px; }
.model-actions .el-button { flex: 1; }
.result-detail { font-size: 12px; line-height: 1.5; word-break: break-all; }

.status-line { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; color: #374151; padding: 4px 0; gap: 8px; }
.val-text { font-size: 12px; font-weight: 600; text-align: right; }
.status-error { margin-top: 6px; font-size: 11.5px; color: #b91c1c; line-height: 1.5; }

.side-footer { margin-top: auto; padding: 16px 20px 20px; border-top: 1px solid #e5e7eb; }
.side-footer p { font-size: 11.5px; color: #6b7280; margin: 10px 0 0; }

.app-header { background: #fff; border-bottom: 1px solid #e5e7eb; display: flex; justify-content: space-between; align-items: center; }
.header-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.header-right { font-size: 12px; color: #6b7280; }
.aside-mask { position: fixed; inset: 0; background: rgba(17,24,39,0.28); z-index: 1999; }

.el-radio-button__original-radio:checked + .el-radio-button__inner { background-color: #111827; border-color: #111827; box-shadow: -1px 0 0 0 #111827; }

@media (max-width: 1100px) {
  .app-aside {
    position: fixed; top: 0; left: 0; bottom: 0; z-index: 2000;
    width: 320px !important; transform: translateX(-105%); transition: transform .25s ease;
    box-shadow: 8px 0 24px rgba(0,0,0,0.12);
  }
  .app-aside.aside-open { transform: translateX(0); }
}
@media (max-width: 760px) {
  .header-right, .cfg-tag { display: none; }
}
</style>
