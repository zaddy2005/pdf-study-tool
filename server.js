require('dotenv').config();

const express = require('express');
const Groq    = require('groq-sdk');
const path    = require('path');
const crypto  = require('crypto');
const Stripe  = require('stripe');
const multer  = require('multer');
const { Resend } = require('resend');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const { Redis } = require('@upstash/redis');
const { Client: QStashClient, Receiver } = require('@upstash/qstash');

// ── Multer — memory storage for contact form attachments ──
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 }, // 5 MB cap
  fileFilter: (_req, file, cb) => {
    const ok = ['image/jpeg', 'image/png', 'application/pdf'];
    cb(null, ok.includes(file.mimetype));
  },
});

const app = express();

// ── Stripe ──
// Lazy init so the server still boots if Stripe env vars aren't set yet.
// (The existing /api/analyze endpoint keeps working; only Stripe routes
//  return a helpful error until you add the keys.)
let _stripe = null;
function getStripe() {
  if (_stripe) return _stripe;
  if (!process.env.STRIPE_SECRET_KEY) {
    throw new Error('STRIPE_SECRET_KEY not set. Add it to your .env file.');
  }
  _stripe = new Stripe(process.env.STRIPE_SECRET_KEY, { apiVersion: '2024-06-20' });
  return _stripe;
}
const PRICE_ID         = process.env.STRIPE_PRICE_ID;           // price_xxx for €9.99/mo recurring
const WEBHOOK_SECRET   = process.env.STRIPE_WEBHOOK_SECRET;     // whsec_xxx
const APP_BASE_URL     = process.env.APP_BASE_URL || 'http://localhost:3000';

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });
const MAX_CHARS = 80_000;                          // Groq fallback path only
const USE_GROQ_FALLBACK = process.env.USE_GROQ_FALLBACK === 'true';

// ── Gemini 2.5 Flash via OpenRouter (PRIMARY LLM) ──
// Routed through OpenRouter to avoid the Google AI Studio pre-payment barrier.
// Uses the same GEMINI_API_KEY env var — just set it to your OpenRouter key.
// ~1M-token context window — a whole 100-page PDF fits in ONE call.
async function callOpenRouter(text) {
  if (!process.env.GEMINI_API_KEY) throw new Error('GEMINI_API_KEY (OpenRouter key) not set.');

  const res = await fetch('https://openrouter.ai/api/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${process.env.GEMINI_API_KEY}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model: 'google/gemini-2.5-flash:free',
      messages: [
        {
          role: 'system',
          content: 'You are a focused study assistant. Extract only what matters for exams. Be concise.',
        },
        {
          role: 'user',
          content: buildPrompt(text),
        },
      ],
    }),
  });

  if (!res.ok) {
    const body = await res.text();
    const err = new Error(`OpenRouter ${res.status}: ${body.slice(0, 200)}`);
    err.status = res.status;
    throw err;
  }

  const data = await res.json();
  return data.choices[0].message.content;
}

// ── Upstash Redis (distributed job store — survives serverless isolation) ──
let _redis = null;
function getRedis() {
  if (_redis) return _redis;
  if (!process.env.UPSTASH_REDIS_REST_URL || !process.env.UPSTASH_REDIS_REST_TOKEN)
    throw new Error('Upstash Redis env vars not set.');
  _redis = new Redis({
    url:   process.env.UPSTASH_REDIS_REST_URL,
    token: process.env.UPSTASH_REDIS_REST_TOKEN,
  });
  return _redis;
}

// ── Upstash QStash (queue + flow control + automatic retries) ──
let _qstash = null;
function getQStash() {
  if (_qstash) return _qstash;
  if (!process.env.QSTASH_TOKEN) throw new Error('QSTASH_TOKEN not set.');
  _qstash = new QStashClient({ token: process.env.QSTASH_TOKEN });
  return _qstash;
}
let _qReceiver = null;
function getQReceiver() {
  if (_qReceiver) return _qReceiver;
  _qReceiver = new Receiver({
    currentSigningKey: process.env.QSTASH_CURRENT_SIGNING_KEY,
    nextSigningKey:    process.env.QSTASH_NEXT_SIGNING_KEY,
  });
  return _qReceiver;
}

const LOCAL_DEV = process.env.LOCAL_DEV === 'true';   // inline-bypass QStash locally
const JOB_TTL   = 3600;                               // job records expire after 1h
const sleep     = ms => new Promise(r => setTimeout(r, ms));

// ── Shared prompt + parser (identical output format to the Groq path) ──
function buildPrompt(text) {
  return (
`Analyze this study material and respond using EXACTLY this format — no deviations:

SUMMARY_START
• [key concept]
• [key concept]
[8–12 bullets total, each a distinct important concept]
SUMMARY_END

QUESTIONS_START
Q1: [exam question]
A1: [clear answer]

Q2: [exam question]
A2: [clear answer]

Q3: [exam question]
A3: [clear answer]

Q4: [exam question]
A4: [clear answer]

Q5: [exam question]
A5: [clear answer]
QUESTIONS_END

Material:

${text}`
  );
}

function parseModelOutput(raw) {
  const summaryBlock = (raw.match(/SUMMARY_START\s*([\s\S]*?)\s*SUMMARY_END/) || [])[1] || '';
  const bullets = summaryBlock
    .split('\n')
    .map(l => l.replace(/^[•\-*]\s*/, '').trim())
    .filter(Boolean);

  const questionsBlock = (raw.match(/QUESTIONS_START\s*([\s\S]*?)\s*QUESTIONS_END/) || [])[1] || '';
  const questions = [];
  const rx = /Q(\d+):\s*([\s\S]*?)\nA\1:\s*([\s\S]*?)(?=\n\nQ\d+:|$)/g;
  let m;
  while ((m = rx.exec(questionsBlock)) !== null) {
    questions.push({ q: m[2].trim(), a: m[3].trim() });
  }
  if (!questions.length) {
    let cur = null;
    for (const line of questionsBlock.split('\n').filter(Boolean)) {
      if (/^Q\d+:/.test(line))            { cur = { q: line.replace(/^Q\d+:\s*/, ''), a: '' }; questions.push(cur); }
      else if (/^A\d+:/.test(line) && cur){ cur.a = line.replace(/^A\d+:\s*/, ''); cur = null; }
    }
  }
  return { bullets, questions };
}

function isRateError(err) {
  const s = err?.status || err?.response?.status || err?.code;
  return s === 429 || /quota|rate limit|resource.?exhausted|too many/i.test(err?.message || '');
}

// Single OpenRouter call with exponential backoff + jitter (backstop to QStash retries).
async function callGeminiWithRetry(text, maxRetries = 4) {
  let lastErr;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await callOpenRouter(text);
    } catch (err) {
      lastErr = err;
      if (isRateError(err) && attempt < maxRetries) {
        const wait = 1000 * 2 ** attempt + Math.random() * 500;   // 1s,2s,4s,8s (+jitter)
        console.warn(`Gemini rate-limited — retry ${attempt + 1} in ${Math.round(wait)}ms`);
        await sleep(wait);
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

// Core worker: one job = one Gemini call. Writes status/result to Redis.
async function processJob(jobId) {
  const redis = getRedis();
  const text = await redis.get(`jobtext:${jobId}`);
  if (text == null) {
    await redis.set(`job:${jobId}`, { status: 'error', error: 'Job text missing or expired.' }, { ex: JOB_TTL });
    await redis.lrem('queue:pending', 0, jobId);
    return;
  }

  await redis.set(`job:${jobId}`, { status: 'processing' }, { ex: JOB_TTL });
  await redis.lrem('queue:pending', 0, jobId);   // no longer "queued" once work starts

  try {
    const raw = await callGeminiWithRetry(String(text));
    const result = parseModelOutput(raw);
    await redis.set(`job:${jobId}`, { status: 'done', result }, { ex: JOB_TTL });
  } catch (err) {
    console.error(`Job ${jobId} failed:`, err?.message);
    if (isRateError(err)) {
      // Leave it retryable: keep status 'processing' and rethrow so QStash retries.
      await redis.set(`job:${jobId}`, { status: 'processing', note: 'rate-limited, retrying' }, { ex: JOB_TTL });
      throw err;
    }
    await redis.set(`job:${jobId}`, { status: 'error', error: err?.message || 'Analysis failed.' }, { ex: JOB_TTL });
  }
}

// ── Resend (email) ──
// Lazy init — server boots fine without RESEND_API_KEY; only /api/contact errors.
let _resend = null;
function getResend() {
  if (_resend) return _resend;
  if (!process.env.RESEND_API_KEY) {
    throw new Error('RESEND_API_KEY not set. Add it to your .env / Vercel env vars.');
  }
  _resend = new Resend(process.env.RESEND_API_KEY);
  return _resend;
}
// Destination inbox for all support messages.
// Set CONTACT_EMAIL in env; no hardcoded fallback so it's never accidentally
// committed to a public repo.
const CONTACT_EMAIL = process.env.CONTACT_EMAIL;

// ──────────────────────────────────────────────────────────────
// STRIPE WEBHOOK — must use raw body, MUST be mounted BEFORE
// any JSON body parser. Stripe signature verification fails
// otherwise.
// ──────────────────────────────────────────────────────────────
app.post(
  '/api/stripe-webhook',
  express.raw({ type: 'application/json' }),
  (req, res) => {
    const sig = req.headers['stripe-signature'];
    let event;

    try {
      event = getStripe().webhooks.constructEvent(req.body, sig, WEBHOOK_SECRET);
    } catch (err) {
      console.error('Webhook signature verification failed:', err.message);
      return res.status(400).send(`Webhook Error: ${err.message}`);
    }

    switch (event.type) {
      case 'checkout.session.completed':
        console.log('✅ checkout.session.completed', event.data.object.id);
        break;
      case 'invoice.paid':
        console.log('✅ invoice.paid', event.data.object.id);
        break;
      case 'customer.subscription.deleted':
        console.log('⚠️  subscription cancelled', event.data.object.id);
        break;
      default:
        console.log(`Unhandled event type: ${event.type}`);
    }

    res.json({ received: true });
  }
);

// ──────────────────────────────────────────────────────────────
// POST /api/process  — invoked by QStash (NOT the browser)
// Raw body parser + QStash signature verification, so it MUST be
// mounted before express.json() (same constraint as the webhook).
// Does the single Gemini call for one job via processJob().
// In LOCAL_DEV this route is unused — /api/submit calls processJob directly.
// ──────────────────────────────────────────────────────────────
app.post('/api/process', express.raw({ type: '*/*' }), async (req, res) => {
  try {
    const bodyStr = Buffer.isBuffer(req.body) ? req.body.toString('utf8') : '';

    if (!LOCAL_DEV) {
      const valid = await getQReceiver().verify({
        signature: req.headers['upstash-signature'],
        body: bodyStr,
      });
      if (!valid) return res.status(401).json({ error: 'Invalid QStash signature' });
    }

    const { jobId } = JSON.parse(bodyStr || '{}');
    if (!jobId) return res.status(400).json({ error: 'Missing jobId' });

    await processJob(jobId);
    res.json({ ok: true });
  } catch (err) {
    console.error('process error:', err?.message);
    // Non-2xx tells QStash to retry (its retry policy is the outer backstop).
    res.status(500).json({ error: err?.message || 'Processing failed.' });
  }
});

// ── JSON body parser for everything else (after webhook) ──
// Raised to 5 MB because /api/analyze now receives extracted PDF text
// (plain UTF-8) instead of binary multipart. Realistic textbook text
// caps around 1–2 MB; 5 MB is a generous ceiling. Vercel's platform
// limit (~4.5 MB) is still the hard upper bound, but plain text is
// far more compact than the binary PDFs it replaces.
app.use(express.json({ limit: '5mb' }));

// ── Static frontend ──
app.use(express.static(path.join(__dirname, 'public')));

// ──────────────────────────────────────────────────────────────
// POST /api/create-checkout-session
// ──────────────────────────────────────────────────────────────
app.post('/api/create-checkout-session', async (_req, res) => {
  if (!PRICE_ID) {
    return res.status(500).json({ error: 'STRIPE_PRICE_ID not configured.' });
  }

  try {
    const session = await getStripe().checkout.sessions.create({
      mode: 'subscription',
      line_items: [{ price: PRICE_ID, quantity: 1 }],
      success_url: `${APP_BASE_URL}/success.html?session_id={CHECKOUT_SESSION_ID}`,
      cancel_url:  `${APP_BASE_URL}/cancel.html`,
      allow_promotion_codes: true,
    });

    res.json({ url: session.url });
  } catch (err) {
    console.error('create-checkout-session error:', err);
    res.status(500).json({ error: err.message || 'Failed to create session.' });
  }
});

// ──────────────────────────────────────────────────────────────
// GET /api/verify-session?session_id=cs_xxx
// ──────────────────────────────────────────────────────────────
app.get('/api/verify-session', async (req, res) => {
  const { session_id } = req.query;
  if (!session_id) return res.status(400).json({ paid: false, error: 'Missing session_id' });

  try {
    const session = await getStripe().checkout.sessions.retrieve(session_id);
    const paid = session.payment_status === 'paid' || session.status === 'complete';
    res.json({ paid, customer_id: session.customer || null });
  } catch (err) {
    console.error('verify-session error:', err);
    res.status(400).json({ paid: false, error: err.message });
  }
});

// ──────────────────────────────────────────────────────────────
// POST /api/contact
// multipart/form-data: { email, subject, message, attachment? }
// Sends a support email via Resend, attaching the file if provided.
// ──────────────────────────────────────────────────────────────
app.post('/api/contact', upload.single('attachment'), async (req, res) => {
  const { email = '', subject = '', message = '' } = req.body || {};

  // Validate
  if (!email.trim() || !subject.trim() || !message.trim()) {
    return res.status(400).json({ error: 'All fields are required.' });
  }
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
    return res.status(400).json({ error: 'Please enter a valid email address.' });
  }
  if (message.trim().length < 10) {
    return res.status(400).json({ error: 'Message must be at least 10 characters.' });
  }
  if (!CONTACT_EMAIL) {
    console.error('CONTACT_EMAIL env var not set — cannot deliver support message.');
    return res.status(500).json({ error: 'Support inbox not configured. Please try again later.' });
  }

  // Build Resend payload
  const emailPayload = {
    from:    'PDF Study Tool <onboarding@resend.dev>',
    to:      [CONTACT_EMAIL],
    replyTo: email.trim(),
    subject: `[Support] ${subject.trim()}`,
    html: `
      <p><strong>From:</strong> ${esc(email)}</p>
      <p><strong>Subject:</strong> ${esc(subject)}</p>
      <hr style="border:none;border-top:1px solid #e5e7eb;margin:12px 0"/>
      <div style="white-space:pre-wrap;font-family:sans-serif;font-size:15px;line-height:1.6">
        ${esc(message)}
      </div>
    `,
  };

  // Attach file if provided
  if (req.file) {
    emailPayload.attachments = [{
      filename: req.file.originalname,
      content:  req.file.buffer,
    }];
  }

  try {
    await getResend().emails.send(emailPayload);
    res.json({
      ok: true,
      message: "Thanks for reaching out. We'll get back to you within 24 hours.",
    });
  } catch (err) {
    console.error('Contact email error:', err);
    res.status(500).json({ error: 'Failed to send your message. Please try again.' });
  }
});

// HTML-escape helper (server-side, for email body only)
function esc(str) {
  return String(str)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;')
    .replace(/\n/g, '<br>');
}

// ──────────────────────────────────────────────────────────────
// POST /api/submit  — browser calls this
// Body: { text: string, pageCount?: number }
// Stores the job in Redis, enqueues it on QStash, returns jobId
// IMMEDIATELY (no waiting). The browser then polls /api/status.
// ──────────────────────────────────────────────────────────────
app.post('/api/submit', async (req, res) => {
  try {
    const text = (req.body?.text || '').trim();
    const pageCount = req.body?.pageCount ?? null;

    if (!text) {
      return res.status(422).json({
        error: 'No readable text found in this PDF. It may be a scanned image with no text layer.',
      });
    }

    const redis = getRedis();
    const jobId = crypto.randomUUID();

    // Store the full text separately so status polls don't drag it around.
    await redis.set(`jobtext:${jobId}`, text, { ex: JOB_TTL });
    await redis.set(`job:${jobId}`, { status: 'queued', pageCount, createdAt: Date.now() }, { ex: JOB_TTL });
    await redis.rpush('queue:pending', jobId);

    if (LOCAL_DEV) {
      // QStash can't reach localhost — process inline, fire-and-forget,
      // so we still return the jobId immediately like production.
      processJob(jobId).catch(e => console.error('inline processJob error:', e?.message));
    } else {
      await getQStash().publishJSON({
        url: `${APP_BASE_URL}/api/process`,
        body: { jobId },
        retries: 3,                                   // QStash auto-retry on non-2xx
        flowControl: { key: 'gemini-free', parallelism: 1 },  // serialize → stay under Gemini free-tier RPM
      });
    }

    res.json({ jobId });
  } catch (err) {
    console.error('submit error:', err?.message);
    res.status(500).json({ error: err?.message || 'Failed to queue analysis.' });
  }
});

// ──────────────────────────────────────────────────────────────
// GET /api/status?jobId=…  — browser polls this every ~2s
// Returns { status: queued|processing|done|error, queuePosition?, result?, error? }
// ──────────────────────────────────────────────────────────────
app.get('/api/status', async (req, res) => {
  try {
    const { jobId } = req.query;
    if (!jobId) return res.status(400).json({ error: 'Missing jobId' });

    const job = await getRedis().get(`job:${jobId}`);
    if (!job) return res.json({ status: 'not_found' });

    if (job.status === 'queued') {
      const pos = await getRedis().lpos('queue:pending', jobId);
      job.queuePosition = (pos === null || pos === undefined) ? null : pos + 1;
    }
    res.json(job);
  } catch (err) {
    console.error('status error:', err?.message);
    res.status(500).json({ error: err?.message || 'Status check failed.' });
  }
});

// ──────────────────────────────────────────────────────────────
// POST /api/analyze  — LEGACY Groq path, now a fallback only.
// Kept behind USE_GROQ_FALLBACK; the browser no longer calls this.
// Body: { text: string, truncated?: boolean, pageCount?: number }
// ──────────────────────────────────────────────────────────────
app.post('/api/analyze', async (req, res) => {
  if (!USE_GROQ_FALLBACK) {
    return res.status(410).json({ error: 'This endpoint is disabled. Use /api/submit (Gemini).' });
  }
  try {
    let text = (req.body?.text || '').trim();
    const clientTruncated = !!req.body?.truncated;

    if (!text) {
      return res.status(422).json({
        error: 'No readable text found in this PDF. It may be a scanned image with no text layer.',
      });
    }

    // Defense-in-depth: even if client doesn't truncate, we cap server-side.
    const serverTruncated = text.length > MAX_CHARS;
    if (serverTruncated) text = text.slice(0, MAX_CHARS);
    const truncated = clientTruncated || serverTruncated;

    // Call Groq
    const completion = await groq.chat.completions.create({
      model: 'llama-3.3-70b-versatile',
      messages: [
        {
          role: 'system',
          content: 'You are a focused study assistant. Extract only what matters for exams. Be concise.',
        },
        {
          role: 'user',
          content:
`Analyze this study material and respond using EXACTLY this format — no deviations:

SUMMARY_START
• [key concept]
• [key concept]
[8–12 bullets total, each a distinct important concept]
SUMMARY_END

QUESTIONS_START
Q1: [exam question]
A1: [clear answer]

Q2: [exam question]
A2: [clear answer]

Q3: [exam question]
A3: [clear answer]

Q4: [exam question]
A4: [clear answer]

Q5: [exam question]
A5: [clear answer]
QUESTIONS_END

Material:

${text}`,
        },
      ],
    });

    const raw = completion.choices[0].message.content;

    // Parse summary
    const summaryBlock = (raw.match(/SUMMARY_START\s*([\s\S]*?)\s*SUMMARY_END/) || [])[1] || '';
    const bullets = summaryBlock
      .split('\n')
      .map(l => l.replace(/^[•\-*]\s*/, '').trim())
      .filter(Boolean);

    // Parse Q&A
    const questionsBlock = (raw.match(/QUESTIONS_START\s*([\s\S]*?)\s*QUESTIONS_END/) || [])[1] || '';
    const questions = [];

    const rx = /Q(\d+):\s*([\s\S]*?)\nA\1:\s*([\s\S]*?)(?=\n\nQ\d+:|$)/g;
    let m;
    while ((m = rx.exec(questionsBlock)) !== null) {
      questions.push({ q: m[2].trim(), a: m[3].trim() });
    }

    // Fallback line-by-line parse
    if (!questions.length) {
      let cur = null;
      for (const line of questionsBlock.split('\n').filter(Boolean)) {
        if (/^Q\d+:/.test(line)) {
          cur = { q: line.replace(/^Q\d+:\s*/, ''), a: '' };
          questions.push(cur);
        } else if (/^A\d+:/.test(line) && cur) {
          cur.a = line.replace(/^A\d+:\s*/, '');
          cur = null;
        }
      }
    }

    res.json({ bullets, questions, truncated });

  } catch (err) {
    console.error(err);
    const status = err.status ?? 500;
    res.status(status).json({ error: err.message || 'Something went wrong.' });
  }
});

// ── General error handler ──
// Always responds with JSON so the frontend's res.json() never chokes.
// Handles express.json() body-too-large (413) cleanly.
app.use((err, _req, res, _next) => {
  if (err?.type === 'entity.too.large') {
    return res.status(413).json({
      error: 'Extracted text is too large for the server. Try a smaller PDF or section.',
    });
  }
  res.status(400).json({ error: err?.message || 'Bad request.' });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`PDF Study Tool running on port ${PORT}`));
