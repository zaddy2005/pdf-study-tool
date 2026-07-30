require('dotenv').config();

const express = require('express');
const Groq    = require('groq-sdk');
const path    = require('path');
const Stripe  = require('stripe');
const multer  = require('multer');
const { Resend } = require('resend');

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
const MAX_CHARS = 80_000;

const SYSTEM_PROMPT =
  'You are a focused study assistant. Extract only what matters for exams. Be concise.';

// Explicit output reservation. Previously unset, which left the reservation
// under the 12,000 TPM ceiling at whatever the API defaults to — undefined
// behaviour on the one limit that actually binds this product.
//
// Why generous rather than tight: the parser requires SUMMARY_END and
// QUESTIONS_END markers, so an under-reserved completion is cut off mid-output,
// fails to parse, and returns NOTHING to the user. Over-reserving only shortens
// the longest analysable document. The failure modes are not symmetric, so the
// error is deliberately taken on the safe side.
//
// 2,000 against the 12,000 ceiling still leaves ~8,600 tokens of document text.
// Revisit once the usage telemetry above shows real completion lengths.
const MAX_COMPLETION_TOKENS = 2000;

// ── Language hint ───────────────────────────────────────────────
// Cheap, dependency-free heuristic. Only ever a *hint* — it exists to
// bucket the chars/token measurements below by language, because German
// tokenises to more tokens per character than English and a single blended
// average would hide that.
function detectLanguageHint(sample) {
  const s = ' ' + sample.slice(0, 4000).toLowerCase() + ' ';
  const count = words => words.reduce((n, w) => n + (s.split(' ' + w + ' ').length - 1), 0);

  const de = count(['der','die','das','und','nicht','ist','ein','eine','mit','für','auch','werden','sich','von','dem','den']);
  const en = count(['the','and','of','to','in','is','are','that','for','with','this','from','as','be']);
  const umlauts = (s.match(/[äöüß]/g) || []).length;

  const deScore = de + umlauts * 2;
  if (deScore >= en * 1.5 && deScore > 5) return 'de';
  if (en >= deScore * 1.5 && en > 5) return 'en';
  return 'unknown';
}

// ── Token-usage telemetry ───────────────────────────────────────
// Groq returns exact token counts on every successful response, so each
// real request is a free chars/token measurement — no offline tokenizer
// needed. Logs COUNTS ONLY; never document content.
//
// charsPerToken here covers the whole prompt (system + instructions +
// document). The fixed overhead is ~0.6% of a full-size request, so this
// is effectively the document ratio; docCharsPerPromptToken is included
// as the deliberately conservative lower bound.
function logTokenUsage({ completion, docText, userPrompt, truncated }) {
  try {
    const u = completion?.usage;
    if (!u) { console.log('[usage] no usage object on response'); return; }

    const promptChars = SYSTEM_PROMPT.length + userPrompt.length;
    const docChars    = docText.length;

    console.log(JSON.stringify({
      tag: 'usage',
      model: 'llama-3.3-70b-versatile',
      lang: detectLanguageHint(docText),
      docChars,
      promptChars,
      promptTokens:     u.prompt_tokens     ?? null,
      completionTokens: u.completion_tokens ?? null,
      totalTokens:      u.total_tokens      ?? null,
      charsPerToken:            u.prompt_tokens ? +(promptChars / u.prompt_tokens).toFixed(3) : null,
      docCharsPerPromptToken:   u.prompt_tokens ? +(docChars    / u.prompt_tokens).toFixed(3) : null,
      truncated: !!truncated,
      tpmCeiling: 12_000,
      maxTokensReserved: MAX_COMPLETION_TOKENS,
      // headroom uses ACTUAL total usage. Comparing it against the reservation
      // is what settles whether the pre-flight size check counts reserved
      // output on top of input, or input alone.
      headroom: u.total_tokens ? 12_000 - u.total_tokens : null,
    }));
  } catch (err) {
    console.log('[usage] logging failed:', err.message);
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
// POST /api/analyze
// Body: { text: string, truncated?: boolean, pageCount?: number }
//
// Client now extracts the PDF text in-browser via pdf.js and sends
// the extracted text as JSON. This removes the binary upload entirely
// — no multer, no pdf-parse, no Vercel 4.5 MB platform ceiling on
// the actual PDF file. Plain text payloads are ~10–50x smaller than
// the binary they came from.
// ──────────────────────────────────────────────────────────────
app.post('/api/analyze', async (req, res) => {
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
    const userPrompt =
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

${text}`;

    const completion = await groq.chat.completions.create({
      model: 'llama-3.3-70b-versatile',
      max_tokens: MAX_COMPLETION_TOKENS,
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user',   content: userPrompt },
      ],
    });

    logTokenUsage({ completion, docText: text, userPrompt, truncated });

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
