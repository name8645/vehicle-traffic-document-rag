import test from 'node:test'
import assert from 'node:assert/strict'
import {
  COMPOSER_WIDTH_MAX,
  COMPOSER_WIDTH_MIN,
  clampComposerWidth,
  isNarrowComposerWidth,
  resolveComposerWidth
} from '../src/composerWidth.js'
import { inferAttachmentCategory, validateChatFiles } from '../src/attachmentRules.js'

const fakeFile = (name, size = 1024) => ({ name, size })

test('输入框宽窄映射：窄<标准<宽，宽档保持原 980px 上限', () => {
  assert.equal(resolveComposerWidth('narrow'), 640)
  assert.equal(resolveComposerWidth('standard'), 820)
  assert.equal(resolveComposerWidth('wide'), 980)
  assert.ok(resolveComposerWidth('narrow') < resolveComposerWidth('standard'))
  assert.ok(resolveComposerWidth('standard') < resolveComposerWidth('wide'))
  assert.equal(isNarrowComposerWidth(resolveComposerWidth('narrow')), true)
  assert.equal(isNarrowComposerWidth(resolveComposerWidth('wide')), false)
})

test('输入框宽度边界：上下限截断且不突破原 980px 最大宽度', () => {
  assert.equal(clampComposerWidth(1), COMPOSER_WIDTH_MIN)
  assert.equal(clampComposerWidth(99999), COMPOSER_WIDTH_MAX)
  assert.equal(COMPOSER_WIDTH_MAX, 980)
  assert.equal(resolveComposerWidth('unknown-mode'), 820)
  assert.equal(clampComposerWidth(NaN), 820)
})

test('四类附件扩展名识别与未知扩展名拒绝', () => {
  assert.equal(inferAttachmentCategory('a.JPG'), 'image')
  assert.equal(inferAttachmentCategory('a.docx'), 'document')
  assert.equal(inferAttachmentCategory('a.mp3'), 'audio')
  assert.equal(inferAttachmentCategory('a.mkv'), 'video')
  assert.equal(inferAttachmentCategory('evil.exe'), '')
})

test('大小上限：恰好等于上限通过，超过 1 字节拒绝，空文件拒绝', () => {
  const cases = [
    ['a.png', 20 * 1024 * 1024],
    ['a.pdf', 30 * 1024 * 1024],
    ['a.mp3', 50 * 1024 * 1024],
    ['a.mp4', 100 * 1024 * 1024]
  ]
  for (const [name, max] of cases) {
    assert.equal(validateChatFiles([fakeFile(name, max)], 0).accepted.length, 1, `${name} 边界值应通过`)
    const over = validateChatFiles([fakeFile(name, max + 1)], 0)
    assert.equal(over.accepted.length, 0)
    assert.equal(over.errors[0].code, 'SIZE_LIMIT')
  }
  assert.equal(validateChatFiles([fakeFile('empty.txt', 0)], 0).errors[0].code, 'EMPTY')
})

test('数量上限：已有 4 个时只能再进 1 个，第 6 个明确报 COUNT_LIMIT', () => {
  const res = validateChatFiles([fakeFile('1.txt'), fakeFile('2.txt')], 4)
  assert.equal(res.accepted.length, 1)
  assert.equal(res.errors.length, 1)
  assert.equal(res.errors[0].code, 'COUNT_LIMIT')
  assert.equal(validateChatFiles([fakeFile('x.exe')], 0).errors[0].code, 'TYPE_UNSUPPORTED')
})
