/**
 * 零依赖中文优先分词器、Markdown 章节感知分块器、停用词查询编译器与高密度摘要提取（Retrieval v2）。
 *
 * 设计要点：
 *   1. 索引分词（tokenizeForIndex）：默认上限 1600，采用两阶段发射——先全量输出所有 ASCII 词
 *      与 CJK Bigram（覆盖 100% 文本首尾，根治 560 字中文块尾部 ~30% 丢词），再以剩余额度补充 Unigram；
 *   2. 章节感知分块（chunkTextWithMeta）：识别 Markdown `#..####` 标题与代码围栏边界，单消息
 *      上限放宽至 128 块（~6 万字），保留每块所属 `section` 与 `chunkIndex`；
 *   3. 查询编译（parseSearchQuery）：对长口语问句剔除中英虚词/寒暄（严守保留全部否定与约束词），
 *      宽松回落上限扩至 40 实词，避免后半句核心实体被前段废话挤掉。
 */

const CJK_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;
const ASCII_WORD_RE = /[a-z0-9]/;

/**
 * 中文口语/提问高频虚词短语（按长度降序匹配，仅用于查询侧拆分，严禁包含任何否定/约束词如「不/没/别/拒绝/放弃/排除/不要」）。
 */
const ZH_FILLER_PHRASES = [...new Set([
  '我记得之前好像', '帮我回忆一下', '帮我翻一下', '帮我找一下', '帮我查一下', '帮我查查', '帮我看看',
  '请问一下之前', '能不能帮我找', '能不能帮我', '我想起来上回', '我想查查上回', '我想起来', '我想查查',
  '之前不是让你', '好像之前说过', '记得之前好像', '当时特别强调', '讨论过的那个', '之前讨论过的',
  '之前调研的那个', '之前讨论', '之前聊过', '之前说过', '之前提到', '之前定好', '之前那次', '之前那个',
  '以前讨论过', '上次聊的', '上回咱们', '上回选', '上回算的', '咱们聊过', '咱们排查', '跟你聊过',
  '在哪条对话里', '那段在哪里', '是什么规范', '怎么安排的', '在哪条对话', '的时候', '的情况下',
  '请问一下', '麻烦帮我', '帮我算过', '帮我找', '帮我翻', '帮我', '麻烦', '请问', '能不能', '可不可以',
  '我记得', '好像', '记得', '之前', '以前', '上次', '上回', '当时', '那次', '那个', '这个', '那些', '这些',
  '关于', '问题', '事情', '一下', '一次', '来着', '对了', '就是', '还是', '以及', '或者', '然后',
  '所以', '但是', '不过', '如果', '因为', '并且', '而且', '其实', '大概', '咱们', '我们', '你们',
  '让你', '跟你', '在哪里', '在哪', '哪里', '哪个', '哪些', '怎么', '如何', '什么', '为什么',
  '有没有', '是不是', '特别', '最后', '里面', '其中', '之间', '时候', '记录', '聊过', '说过',
  '讨论', '提到', '算过',
])].sort((a, b) => [...b].length - [...a].length);

const ZH_STOP_CHARS = new Set([
  '的', '了', '在', '是', '我', '你', '他', '她', '它', '们', '过', '吗', '呢', '啊', '吧', '呀',
  '着', '把', '被', '给', '让', '对', '从', '到', '和', '与', '跟', '就', '都', '也', '还', '很',
  '太', '挺', '真', '蛮', '嘛', '么', '个', '条', '份', '次', '回', '段', '里', '去', '来',
]);

const EN_STOP_WORDS = new Set([
  // 冠词/系动词/助动词（严禁加入任何否定词如 not/no/never/none/without 及常见编程关键字如 new/type/use/get/set/try）
  'the', 'a', 'an', 'is', 'are', 'was', 'were', 'am', 'be', 'been', 'being',
  'do', 'does', 'did', 'doing', 'done', 'have', 'has', 'had', 'having',
  'will', 'shall', 'may', 'might', 'must', 'can', 'could', 'would', 'should',
  // 介词/连词/代词/限定词
  'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from', 'about', 'as', 'into',
  'up', 'down', 'out', 'off', 'over', 'under', 'through', 'between', 'during', 'until', 'while',
  'that', 'this', 'these', 'those', 'it', 'its', 'they', 'them', 'their',
  'he', 'him', 'his', 'she', 'her', 'hers', 'we', 'us', 'our', 'you', 'your', 'i', 'me', 'my',
  'and', 'or', 'but', 'if', 'then', 'so', 'than', 'because', 'since', 'though', 'although',
  'what', 'which', 'who', 'where', 'when', 'how', 'why',
  'all', 'any', 'both', 'each', 'few', 'many', 'more', 'most', 'much', 'some', 'such', 'other', 'another', 'every',
  // 高频英文口语寒暄与缩写碎片（仅长问句触发，且保留全部否定与实体词）
  'here', 'there', 'just', 'now', 'only', 'also', 'already', 'always', 'still', 'too', 'very',
  'even', 'ever', 'often', 'again', 'once', 'well', 'back', 'away', 'really', 'quite', 'pretty',
  'maybe', 'perhaps', 'actually', 'probably', 'lately', 'recently', 'currently', 'previously', 'earlier', 'ago',
  'please', 'help', 'find', 'something', 'anything', 'everything', 'things', 'thing', 'someone', 'anyone',
  'suggest', 'recommend', 'recommended', 'recommendation', 'recommendations', 'advice', 'tips', 'tip', 'ideas', 'idea',
  'remind', 'remember', 'recall', 'mention', 'mentioned', 'conversation', 'previous', 'follow', 'wondering',
  'want', 'wanted', 'need', 'needed', 'like', 'feel', 'feeling', 'felt', 'think', 'thinking', 'thought',
  'know', 'knew', 'tell', 'told', 'say', 'said', 'got', 'getting', 'made', 'making',
  'take', 'took', 'taken', 'go', 'going', 'went', 'gone', 'come', 'came', 'give', 'gave',
  // 英文撇号缩写的孤立词尾碎片（I'm / Mary's / I've / you're / we'll / I'd / don't）
  'm', 's', 't', 've', 're', 'll', 'd',
]);

export function normalizeText(text: string): string {
  return String(text || '').normalize('NFKC').toLowerCase();
}

/** 格式化稳定 UTC 日期 YYYY-MM-DD（供 Contextual Prefix 与跨会话 RAG 日期标注共用） */
export function formatDateYmd(ts?: number | null): string {
  if (!ts || !Number.isFinite(ts) || ts <= 0) return '';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return '';
  return d.toISOString().slice(0, 10);
}

/** 构造 Contextual Retrieval 轻量前缀（供索引分词与向量嵌入，不污染原展示正文） */
export function buildContextualPrefix(meta: {
  title?: string;
  section?: string | null;
  sourceCreatedAt?: number | null;
}): string {
  const parts: string[] = [];
  const title = String(meta.title || '').trim();
  if (title) parts.push(title);
  const dateStr = formatDateYmd(meta.sourceCreatedAt);
  if (dateStr) parts.push(dateStr);
  const sec = String(meta.section || '').trim();
  if (sec && sec !== title) parts.push(sec);
  return parts.length ? `[${parts.join(' · ')}]` : '';
}

/** 拆出有序原始词段（中文段 / 英文数字词），供索引与查询共用 */
function extractSegments(text: string): Array<{ kind: 'cjk' | 'ascii'; value: string }> {
  const norm = normalizeText(text);
  const out: Array<{ kind: 'cjk' | 'ascii'; value: string }> = [];
  let i = 0;
  while (i < norm.length) {
    const ch = norm[i];
    if (CJK_RE.test(ch)) {
      let j = i + 1;
      while (j < norm.length && CJK_RE.test(norm[j])) j += 1;
      out.push({ kind: 'cjk', value: norm.slice(i, j) });
      i = j;
      continue;
    }
    if (ASCII_WORD_RE.test(ch)) {
      let j = i + 1;
      while (j < norm.length && (ASCII_WORD_RE.test(norm[j]) || ((norm[j] === '_' || norm[j] === '-' || norm[j] === '.') && j + 1 < norm.length && ASCII_WORD_RE.test(norm[j + 1])))) {
        j += 1;
      }
      out.push({ kind: 'ascii', value: norm.slice(i, j) });
      i = j;
      continue;
    }
    i += 1;
  }
  return out;
}

/**
 * 索引态分词：返回空格分隔 token 串，供 FTS5 unicode61 与内存 BM25 使用。
 * 两阶段发射保证即使长文本逼近 maxTokens，全段 ASCII 词与 CJK Bigram 也 100% 不丢失尾部。
 */
export function tokenizeForIndex(text: string, maxTokens = 1600): string {
  const segs = extractSegments(text);
  const tokens: string[] = [];

  // 阶段 1：优先放完所有高区分度 token（ASCII 完整词 + 复合子词 + 全部 CJK Bigram + 单字 CJK）
  for (const seg of segs) {
    if (tokens.length >= maxTokens) break;
    if (seg.kind === 'ascii') {
      tokens.push(seg.value);
      if (/[-_.]/.test(seg.value)) {
        for (const part of seg.value.split(/[-_.]+/)) {
          if (part && part !== seg.value && tokens.length < maxTokens) tokens.push(part);
        }
      }
      continue;
    }
    const chars = [...seg.value];
    if (chars.length === 1) {
      tokens.push(chars[0]);
    } else {
      for (let k = 0; k + 1 < chars.length && tokens.length < maxTokens; k += 1) {
        tokens.push(chars[k] + chars[k + 1]);
      }
    }
  }

  // 阶段 2：用剩余额度补充 CJK Unigram（保证单字查询与短词覆盖，且不会挤掉尾部 Bigram）
  for (const seg of segs) {
    if (tokens.length >= maxTokens) break;
    if (seg.kind !== 'cjk') continue;
    const chars = [...seg.value];
    if (chars.length <= 1) continue;
    for (let k = 0; k < chars.length && tokens.length < maxTokens; k += 1) {
      tokens.push(chars[k]);
    }
  }

  return tokens.join(' ');
}

function ftsQuote(tok: string): string {
  return `"${tok.replace(/"/g, '""')}"`;
}

/** 清理长口语查询中的寒暄/虚词短语，将其替换为空格边界以暴露核心实词段 */
function stripConversationalFillers(query: string): string {
  const norm = normalizeText(query);
  // 短查询（< 8 字）直接原样保留，绝不过度清洗导致误伤
  if ([...norm].length < 8) return norm;
  let s = norm;
  for (const phrase of ZH_FILLER_PHRASES) {
    if (s.includes(phrase)) {
      s = s.split(phrase).join(' ');
    }
  }
  return s.replace(/\s+/g, ' ').trim();
}

/** 修剪中文词段首尾单字虚词（如「去那边旅游的」→「旅游」），绝不删除否定词 */
function trimCjkStopEdges(cjk: string): string {
  const chars = [...cjk];
  if (chars.length <= 2) return cjk;
  let l = 0;
  let r = chars.length;
  while (r - l > 2 && ZH_STOP_CHARS.has(chars[l])) l += 1;
  while (r - l > 2 && ZH_STOP_CHARS.has(chars[r - 1])) r -= 1;
  return chars.slice(l, r).join('');
}

export interface ParsedQuery {
  strictFts: string;
  relaxedFts: string;
  bm25Terms: string[];
  rawTerms: string[];
  /** 核心实词个数（供假前提/噪声覆盖率判定） */
  contentTermCount: number;
}

/** 将用户查询编译为 FTS5 严格/宽松表达、BM25 词项与原文高亮词 */
export function parseSearchQuery(query: string): ParsedQuery {
  const rawNorm = normalizeText(query);
  const cleaned = stripConversationalFillers(rawNorm);
  const rawSegs = extractSegments(rawNorm);
  const cleanedSegs = extractSegments(cleaned);

  // 过滤英文停用词与中文虚词边角，若过滤后为空则自动回落原始词段
  const filteredSegs: Array<{ kind: 'cjk' | 'ascii'; value: string }> = [];
  const isLongQuery = [...rawNorm].length >= 8;
  for (const seg of cleanedSegs) {
    if (seg.kind === 'ascii') {
      if (isLongQuery && EN_STOP_WORDS.has(seg.value)) continue;
      filteredSegs.push(seg);
      continue;
    }
    const trimmed = isLongQuery ? trimCjkStopEdges(seg.value) : seg.value;
    const chars = [...trimmed];
    if (isLongQuery && chars.length === 1 && ZH_STOP_CHARS.has(chars[0])) continue;
    if (isLongQuery && chars.every((c) => ZH_STOP_CHARS.has(c))) continue;
    filteredSegs.push({ kind: 'cjk', value: trimmed });
  }

  const segs = filteredSegs.length ? filteredSegs : rawSegs;
  const strictGroups: string[] = [];
  const relaxedTokens: string[] = [];
  const bm25Terms: string[] = [];
  const rawTerms: string[] = [];
  const seenRelaxed = new Set<string>();
  const seenBm25 = new Set<string>();
  const seenRaw = new Set<string>();

  const pushUnique = (list: string[], seen: Set<string>, v: string) => {
    if (!v || seen.has(v)) return;
    seen.add(v);
    list.push(v);
  };

  for (const seg of segs) {
    if (seg.kind === 'ascii') {
      pushUnique(rawTerms, seenRaw, seg.value);
      // 严格 AND 保留 ≥2 字符前缀通配（支持侧栏增量键入如 "sq" 命中 "sqlite"）；
      // 宽松 OR 仅对 ≥4 字符实词开启前缀通配，防止 2~3 字母短词在大库里触发全词表前缀爆炸
      const strictExpr = seg.value.length >= 2 ? `${ftsQuote(seg.value)}*` : ftsQuote(seg.value);
      const relaxedExpr = seg.value.length >= 4 ? `${ftsQuote(seg.value)}*` : ftsQuote(seg.value);
      strictGroups.push(strictExpr);
      pushUnique(relaxedTokens, seenRelaxed, relaxedExpr);
      pushUnique(bm25Terms, seenBm25, seg.value);
      // 复合标识符在宽松路补充子词（跳过英文虚词子词如 coffee-to-water 中的 to），提高局部容错
      if (/[-_.]/.test(seg.value)) {
        for (const part of seg.value.split(/[-_.]+/)) {
          if (part.length < 2) continue;
          if (isLongQuery && EN_STOP_WORDS.has(part)) continue;
          pushUnique(relaxedTokens, seenRelaxed, part.length >= 4 ? `${ftsQuote(part)}*` : ftsQuote(part));
          pushUnique(bm25Terms, seenBm25, part);
        }
      }
      continue;
    }

    const chars = [...seg.value];
    if (chars.length === 1) {
      pushUnique(rawTerms, seenRaw, chars[0]);
      const expr = ftsQuote(chars[0]);
      strictGroups.push(expr);
      pushUnique(relaxedTokens, seenRelaxed, expr);
      pushUnique(bm25Terms, seenBm25, chars[0]);
    } else {
      // 短中文词整词进高亮词，长连续中文段保留核心片段
      pushUnique(rawTerms, seenRaw, chars.length <= 8 ? seg.value : chars.slice(0, 6).join(''));
      const bigrams: string[] = [];
      for (let k = 0; k + 1 < chars.length; k += 1) {
        const bg = chars[k] + chars[k + 1];
        // 长问句下跳过纯虚字 bigram（如「的时」「了就」）防止在宽松 OR 中捞出全库噪音
        if (isLongQuery && ZH_STOP_CHARS.has(chars[k]) && ZH_STOP_CHARS.has(chars[k + 1])) continue;
        bigrams.push(ftsQuote(bg));
        pushUnique(relaxedTokens, seenRelaxed, ftsQuote(bg));
        pushUnique(bm25Terms, seenBm25, bg);
      }
      if (!bigrams.length) {
        const bg = chars[0] + chars[1];
        bigrams.push(ftsQuote(bg));
        pushUnique(relaxedTokens, seenRelaxed, ftsQuote(bg));
        pushUnique(bm25Terms, seenBm25, bg);
      }
      // 同一连续中文词内的 bigram 用 AND 串起来，精确表达短语
      strictGroups.push(bigrams.length > 1 ? `(${bigrams.join(' AND ')})` : bigrams[0]);
    }
  }

  return {
    strictFts: strictGroups.slice(0, 14).join(' AND '),
    relaxedFts: relaxedTokens.slice(0, 40).join(' OR '),
    bm25Terms: bm25Terms.slice(0, 48),
    rawTerms: rawTerms.slice(0, 16),
    contentTermCount: segs.length,
  };
}

export interface TextChunk {
  content: string;
  section: string;
  chunkIndex: number;
}

/** 按句末标点优先切分超长单段，避免生硬劈断关键词 */
function splitOversizedParagraph(para: string, maxChars: number, overlap: number): string[] {
  const out: string[] = [];
  let pos = 0;
  while (pos < para.length) {
    let end = Math.min(para.length, pos + maxChars);
    if (end < para.length) {
      // 在后 30% 区间内找句号/问号/感叹号/换行，平滑落刀
      const floor = pos + Math.floor(maxChars * 0.7);
      let cut = -1;
      for (let i = end; i > floor; i -= 1) {
        const ch = para[i - 1];
        if (ch === '。' || ch === '！' || ch === '？' || ch === '\n' || ch === '.' || ch === ';' || ch === '；') {
          cut = i;
          break;
        }
      }
      if (cut > floor) end = cut;
    }
    const piece = para.slice(pos, end).trim();
    if (piece) out.push(piece);
    if (end >= para.length) break;
    pos = Math.max(pos + 1, end - overlap);
  }
  return out;
}

/**
 * Markdown 章节与代码围栏感知的语义分块器（支持 ~6 万字单条深度报告，默认 maxChunks=128）。
 * 每块携带所属 `section`（最近 Markdown 标题）与连续 `chunkIndex`（供邻块扩展）。
 */
export function chunkTextWithMeta(text: string, maxChars = 560, overlap = 80, maxChunks = 128): TextChunk[] {
  const clean = String(text || '').replace(/\r\n/g, '\n').trim();
  if (!clean) return [];

  // 提取首行 Markdown 标题作为初始章节名
  const firstHeading = clean.match(/^#{1,4}\s+([^\n]+)/);
  if (clean.length <= maxChars) {
    return [{
      content: clean,
      section: firstHeading ? firstHeading[1].trim().slice(0, 80) : '',
      chunkIndex: 0,
    }];
  }

  // 第一步：将原文拆成逻辑块（尊重 ``` / ~~~ 代码围栏与 #..#### 标题行）
  const blocks: Array<{ kind: 'heading' | 'para'; text: string; headingText?: string }> = [];
  const lines = clean.split('\n');
  let curLines: string[] = [];
  let inFence = false;
  let fenceChar = '';

  const flushCur = () => {
    const joined = curLines.join('\n').trim();
    if (joined) blocks.push({ kind: 'para', text: joined });
    curLines = [];
  };

  for (const line of lines) {
    const fenceMatch = line.match(/^\s*(`{3,}|~{3,})/);
    if (fenceMatch) {
      if (!inFence) {
        inFence = true;
        fenceChar = fenceMatch[1][0];
      } else if (fenceMatch[1][0] === fenceChar) {
        inFence = false;
        fenceChar = '';
      }
      curLines.push(line);
      continue;
    }

    if (!inFence) {
      const hMatch = line.match(/^(#{1,4})\s+(.+?)\s*#*$/);
      if (hMatch) {
        flushCur();
        blocks.push({ kind: 'heading', text: line.trim(), headingText: hMatch[2].trim().slice(0, 80) });
        continue;
      }
      if (!line.trim()) {
        flushCur();
        continue;
      }
    }
    curLines.push(line);
  }
  flushCur();

  // 第二步：按章节边界打包分块（跨章节不带上一章尾段 overlap 避免串味）
  const chunks: TextChunk[] = [];
  let currentSection = '';
  let buf = '';
  let bufSection = '';

  const flushBuf = () => {
    const trimmed = buf.trim();
    if (trimmed && chunks.length < maxChunks) {
      chunks.push({ content: trimmed, section: bufSection, chunkIndex: chunks.length });
    }
    buf = '';
  };

  for (const blk of blocks) {
    if (chunks.length >= maxChunks) break;
    if (blk.kind === 'heading') {
      if (buf) flushBuf();
      currentSection = blk.headingText || '';
      bufSection = currentSection;
      buf = blk.text;
      continue;
    }

    const para = blk.text;
    if (para.length > maxChars) {
      if (buf) flushBuf();
      const pieces = splitOversizedParagraph(para, maxChars, overlap);
      for (const p of pieces) {
        if (chunks.length >= maxChunks) break;
        chunks.push({ content: p, section: currentSection, chunkIndex: chunks.length });
      }
      continue;
    }

    if (buf && buf.length + 2 + para.length > maxChars) {
      const tail = overlap > 0 && bufSection === currentSection ? buf.slice(-overlap).trim() : '';
      flushBuf();
      bufSection = currentSection;
      buf = tail && tail.length + 1 + para.length <= maxChars ? `${tail}\n${para}` : para;
    } else {
      if (!buf) bufSection = currentSection;
      buf = buf ? `${buf}\n\n${para}` : para;
    }
  }
  if (buf && chunks.length < maxChunks) flushBuf();
  return chunks.slice(0, maxChunks);
}

/** 兼容入口：返回纯正文数组（默认上限已放宽至 128 块） */
export function chunkText(text: string, maxChars = 560, overlap = 80, maxChunks = 128): string[] {
  return chunkTextWithMeta(text, maxChars, overlap, maxChunks).map((c) => c.content);
}

/** 字符二元组余弦相似度（零外部 API 时的轻量模糊/形态补位通道） */
export function charBigramCosine(a: string, b: string): number {
  const grams = (s: string): Map<string, number> => {
    const compact = normalizeText(s).replace(/\s+/g, '');
    const map = new Map<string, number>();
    const chars = [...compact];
    if (chars.length === 1) {
      map.set(chars[0], 1);
      return map;
    }
    for (let i = 0; i + 1 < chars.length; i += 1) {
      const g = chars[i] + chars[i + 1];
      map.set(g, (map.get(g) || 0) + 1);
    }
    return map;
  };
  const ga = grams(a);
  const gb = grams(b);
  if (!ga.size || !gb.size) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (const [k, v] of ga) {
    normA += v * v;
    const bv = gb.get(k);
    if (bv) dot += v * bv;
  }
  for (const v of gb.values()) normB += v * v;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB) || 1);
}

/** 提取命中最密集的原文上下文窗口（按 Unicode 码点切片，不劈断 Emoji，按命中密度择优） */
export function extractBestSnippet(text: string, rawTerms: string[], width = 88): string {
  const flat = String(text || '').replace(/\s+/g, ' ').trim();
  if (!flat) return '';
  const chars = [...flat];
  if (chars.length <= width) return flat;

  const lower = flat.toLowerCase();
  const terms = [...new Set(rawTerms.map((t) => String(t || '').trim().toLowerCase()).filter(Boolean))];
  const hits: Array<{ pos: number; weight: number; termIdx: number }> = [];

  for (let ti = 0; ti < terms.length; ti += 1) {
    const term = terms[ti];
    let from = 0;
    let count = 0;
    while (count < 4) {
      const idx = lower.indexOf(term, from);
      if (idx < 0) break;
      const cp = [...flat.slice(0, idx)].length;
      hits.push({ pos: cp, weight: Math.min(8, term.length), termIdx: ti });
      from = idx + Math.max(1, term.length);
      count += 1;
    }
  }

  if (!hits.length) {
    return `${chars.slice(0, width).join('')}…`;
  }

  // 挑命中词种类最多、权重最高的窗口中心
  let bestPos = hits[0].pos;
  let bestScore = -1;
  for (const anchor of hits) {
    const winStart = Math.max(0, anchor.pos - Math.floor(width * 0.35));
    const winEnd = winStart + width;
    const seenTerms = new Set<number>();
    let sc = 0;
    for (const h of hits) {
      if (h.pos >= winStart && h.pos < winEnd && !seenTerms.has(h.termIdx)) {
        seenTerms.add(h.termIdx);
        sc += h.weight;
      }
    }
    if (sc > bestScore) {
      bestScore = sc;
      bestPos = anchor.pos;
    }
  }

  const start = Math.max(0, bestPos - Math.floor(width * 0.35));
  const end = Math.min(chars.length, start + width);
  return `${start > 0 ? '…' : ''}${chars.slice(start, end).join('')}${end < chars.length ? '…' : ''}`;
}
