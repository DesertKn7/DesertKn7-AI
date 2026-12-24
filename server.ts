import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_GEMINI_MODELS = new Set([
  'gemini-helium',
  'gemini-3.5-flash-lite',
  'gemini-4-hydrogen',
]);

const ALLOWED_THINKING_LEVELS = new Set(['minimal', 'low', 'medium', 'high']);

const AGENT_RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    reply: {
      type: 'string',
      description: 'Concise, direct plain-text answer in minimal Linux system style.',
    },
    actions: {
      type: 'array',
      description: 'Optional vault identity changes requested by the user.',
      items: {
        type: 'object',
        properties: {
          type: {
            type: 'string',
            enum: ['add_identity', 'edit_identity', 'remove_identity'],
          },
          name: { type: 'string' },
          role: { type: 'string' },
          notes: { type: 'string' },
          target: { type: 'string' },
          newName: { type: 'string' },
          newRole: { type: 'string' },
          newNotes: { type: 'string' },
        },
        required: ['type'],
      },
    },
  },
  required: ['reply', 'actions'],
};

interface AgentMessageInput {
  role: 'user' | 'assistant';
  text: string;
}

interface AgentActionOutput {
  type: 'add_identity' | 'edit_identity' | 'remove_identity';
  name?: string;
  role?: string;
  notes?: string;
  target?: string;
  newName?: string;
  newRole?: string;
  newNotes?: string;
}

interface ProfileSummary {
  id: string;
  name: string;
  role: string;
  notes?: string;
  faceSampleCount: number;
  voiceSampleCount: number;
  engine: string;
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function getCustomProviderConfig(): { baseUrl: string; apiKey: string | null; model: string } | null {
  const rawUrl = process.env.CUSTOM_AI_BASE_URL?.trim();
  if (!rawUrl) return null;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return null;
    if (parsed.hostname === '169.254.169.254') return null;
    const baseUrl = rawUrl.replace(/\/+$/, '');
    const apiKey = process.env.CUSTOM_AI_API_KEY?.trim() || null;
    const model = process.env.CUSTOM_AI_MODEL?.trim() || 'gpt-4o-mini';
    return { baseUrl, apiKey, model };
  } catch {
    return null;
  }
}

function sanitizeActions(raw: unknown): AgentActionOutput[] {
  if (!Array.isArray(raw)) return [];
  const clean: AgentActionOutput[] = [];
  for (const item of raw.slice(0, 25)) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    if (rec.type === 'add_identity' && typeof rec.name === 'string' && rec.name.trim()) {
      clean.push({
        type: 'add_identity',
        name: rec.name.trim().slice(0, 120),
        role: typeof rec.role === 'string' ? rec.role.trim().slice(0, 120) : undefined,
        notes: typeof rec.notes === 'string' ? rec.notes.trim().slice(0, 400) : undefined,
      });
    } else if (rec.type === 'edit_identity' && typeof rec.target === 'string' && rec.target.trim()) {
      clean.push({
        type: 'edit_identity',
        target: rec.target.trim().slice(0, 120),
        newName: typeof rec.newName === 'string' && rec.newName.trim() ? rec.newName.trim().slice(0, 120) : undefined,
        newRole: typeof rec.newRole === 'string' ? rec.newRole.trim().slice(0, 120) : undefined,
        newNotes: typeof rec.newNotes === 'string' ? rec.newNotes.trim().slice(0, 400) : undefined,
      });
    } else if (rec.type === 'remove_identity' && typeof rec.target === 'string' && rec.target.trim()) {
      clean.push({
        type: 'remove_identity',
        target: rec.target.trim().slice(0, 120),
      });
    }
  }
  return clean;
}

function parseAgentJson(rawText: string): { reply: string; actions: AgentActionOutput[] } {
  const trimmed = rawText.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : trimmed;
  try {
    const parsed = JSON.parse(candidate) as Record<string, unknown>;
    return {
      reply: typeof parsed.reply === 'string' && parsed.reply.trim() ? parsed.reply.trim() : 'Done.',
      actions: sanitizeActions(parsed.actions),
    };
  } catch {
    return { reply: trimmed || 'No response generated.', actions: [] };
  }
}

function buildSystemInstruction(profiles: ProfileSummary[], recentSummary: string): string {
  const profileLines =
    profiles.length === 0
      ? 'Vault is currently empty (0 identities).'
      : profiles
          .slice(0, 200)
          .map(
            (p) =>
              `- id=${p.id} | name="${p.name}" | role="${p.role || 'member'}" | notes="${p.notes || ''}" | face=${p.faceSampleCount} (${p.engine}) | voice=${p.voiceSampleCount}`,
          )
          .join('\n');

  return [
    'You are the built-in AI Agent inside DesertKn7, a minimal Arch/Ubuntu-style offline-first biometric identity OS.',
    'Keep responses concise, direct, and plain-text (no fluff or markdown spam).',
    'You can manage identities in the user vault by returning structured actions alongside your reply:',
    '- add_identity: { type: "add_identity", name, role?, notes? } — no limits on count.',
    '- edit_identity: { type: "edit_identity", target (id or exact name), newName?, newRole?, newNotes? }.',
    '- remove_identity: { type: "remove_identity", target (id or exact name) } — the UI asks the user to confirm before deleting.',
    'Only emit actions when the user clearly asks to add, create, rename, edit, update, or remove/delete identities.',
    'Never invent raw face/voice biometric embeddings or claim you saw the camera unless described in the context.',
    '',
    'Current vault identities (metadata only, zero raw biometric vectors):',
    profileLines,
    recentSummary ? `\nRecent recognition summary:\n${recentSummary.slice(0, 1200)}` : '',
  ].join('\n');
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '512kb' }));

  app.get('/api/agent/status', (_req: Request, res: Response) => {
    const geminiConfigured = Boolean(getGeminiClient());
    const custom = getCustomProviderConfig();
    res.json({
      geminiConfigured,
      customConfigured: Boolean(custom),
      customModel: custom ? custom.model : null,
      defaultProvider: 'gemini',
      geminiModels: Array.from(ALLOWED_GEMINI_MODELS),
    });
  });

  app.post('/api/agent/chat', async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const provider = body.provider === 'custom' ? 'custom' : 'gemini';
    const rawModel = typeof body.model === 'string' ? body.model.trim() : 'gemini-helium';
    const rawThinking = typeof body.thinkingLevel === 'string' ? body.thinkingLevel.trim() : 'low';
    const rawMessages = Array.isArray(body.messages) ? body.messages : [];
    const rawProfiles = Array.isArray(body.profiles) ? body.profiles : [];
    const recentSummary = typeof body.recentSummary === 'string' ? body.recentSummary : '';

    const messages: AgentMessageInput[] = rawMessages
      .filter(
        (m): m is AgentMessageInput =>
          Boolean(m) &&
          typeof m === 'object' &&
          ((m as Record<string, unknown>).role === 'user' || (m as Record<string, unknown>).role === 'assistant') &&
          typeof (m as Record<string, unknown>).text === 'string' &&
          ((m as Record<string, unknown>).text as string).trim().length > 0,
      )
      .slice(-16)
      .map((m) => ({
        role: m.role,
        text: m.text.trim().slice(0, 4000),
      }));

    if (messages.length === 0) {
      res.status(400).json({ error: 'Message text is required.' });
      return;
    }

    const profiles: ProfileSummary[] = rawProfiles
      .filter((p): p is Record<string, unknown> => Boolean(p) && typeof p === 'object' && typeof (p as Record<string, unknown>).name === 'string')
      .map((p) => ({
        id: typeof p.id === 'string' ? p.id.slice(0, 120) : '',
        name: (p.name as string).slice(0, 120),
        role: typeof p.role === 'string' ? p.role.slice(0, 120) : 'member',
        notes: typeof p.notes === 'string' ? p.notes.slice(0, 400) : '',
        faceSampleCount: typeof p.faceSampleCount === 'number' ? p.faceSampleCount : 0,
        voiceSampleCount: typeof p.voiceSampleCount === 'number' ? p.voiceSampleCount : 0,
        engine: typeof p.engine === 'string' ? p.engine.slice(0, 40) : 'none',
      }));

    const systemInstruction = buildSystemInstruction(profiles, recentSummary);
    const transcript = messages
      .map((m) => `${m.role === 'user' ? 'User' : 'Agent'}: ${m.text}`)
      .join('\n\n');

    if (provider === 'custom') {
      const custom = getCustomProviderConfig();
      if (!custom) {
        res.status(400).json({
          error:
            'Custom provider not configured. Set CUSTOM_AI_BASE_URL (and optional CUSTOM_AI_API_KEY / CUSTOM_AI_MODEL) in Settings > Secrets, or switch back to Gemini.',
        });
        return;
      }

      try {
        const headers: Record<string, string> = {
          'Content-Type': 'application/json',
        };
        if (custom.apiKey) {
          headers.Authorization = `Bearer ${custom.apiKey}`;
        }
        const endpoint = custom.baseUrl.endsWith('/chat/completions')
          ? custom.baseUrl
          : `${custom.baseUrl}/chat/completions`;

        const upstream = await fetch(endpoint, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            model: custom.model,
            messages: [
              {
                role: 'system',
                content:
                  systemInstruction +
                  '\nRespond strictly as JSON with shape {"reply": string, "actions": Array<{type:"add_identity"|"edit_identity"|"remove_identity", ...}>}.',
              },
              ...messages.map((m) => ({ role: m.role, content: m.text })),
            ],
            response_format: { type: 'json_object' },
          }),
          signal: AbortSignal.timeout(30000),
        });

        if (!upstream.ok) {
          const errText = await upstream.text().catch(() => '');
          res.status(upstream.status).json({
            error: `Custom AI endpoint returned ${upstream.status}${errText ? `: ${errText.slice(0, 200)}` : ''}`,
          });
          return;
        }

        const data = (await upstream.json()) as {
          choices?: Array<{ message?: { content?: string } }>;
        };
        const content = data.choices?.[0]?.message?.content ?? '';
        const parsed = parseAgentJson(content);
        res.json({ ...parsed, provider: 'custom', model: custom.model });
      } catch (err) {
        res.status(502).json({
          error: err instanceof Error ? err.message : 'Failed to reach custom AI endpoint.',
        });
      }
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'GEMINI_API_KEY is not configured on the server. Add it in Settings > Secrets, or switch the agent to Local Offline mode.',
      });
      return;
    }

    const model = ALLOWED_GEMINI_MODELS.has(rawModel) ? rawModel : 'gemini-helium';
    const thinkingLevel = ALLOWED_THINKING_LEVELS.has(rawThinking)
      ? (rawThinking as 'minimal' | 'low' | 'medium' | 'high')
      : 'low';
    const supportsMinimal = model === 'gemini-helium' || model === 'gemini-3.5-flash-lite';
    const safeThinking = !supportsMinimal && thinkingLevel === 'minimal' ? 'low' : thinkingLevel;

    try {
      const interaction = await ai.interactions.create({
        model,
        input: transcript,
        system_instruction: systemInstruction,
        generation_config: {
          thinking_level: safeThinking,
        },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: AGENT_RESPONSE_SCHEMA,
        },
        store: false,
      });

      const parsed = parseAgentJson(interaction.output_text ?? '');
      res.json({ ...parsed, provider: 'gemini', model });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Gemini agent request failed.';
      res.status(502).json({ error: message });
    }
  });

  const port = Number(process.env.PORT) || 3000;
  const http = await import('http');
  const httpServer = http.createServer(app);

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
        watch: process.env.DISABLE_HMR === 'true' ? null : {},
      },
      appType: 'spa',
    });
    app.get('/@vite/client', async (_req: Request, res: Response, next) => {
      try {
        const transformed = await vite.transformRequest('/@vite/client');
        if (!transformed?.code) {
          return next();
        }
        const noopTransport =
          'const transport = normalizeModuleRunnerTransport({ async connect() {}, async disconnect() {}, send() {} });\n';
        const patched = transformed.code
          .replace(
            /const transport = normalizeModuleRunnerTransport\([\s\S]*?(?=let willUnload = false;)/,
            noopTransport
          )
          .replace(
            /transport\.connect\(createHMRHandler\(handleMessage\)\);/,
            'transport.connect({ onMessage() {}, onDisconnect() {} });'
          );
        res
          .status(200)
          .type('application/javascript')
          .setHeader('Cache-Control', 'no-store')
          .send(patched);
      } catch {
        next();
      }
    });
    app.use(vite.middlewares);
  } else {
    const distDir = process.env.VEKTOR_DIST_DIR || path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('/{*splat}', (_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  const host = process.env.HOST || '0.0.0.0';
  await new Promise<void>((resolve, reject) => {
    httpServer.once('error', reject);
    httpServer.listen(port, host, () => {
      console.log(`DesertKn7 server listening on http://${host}:${port}`);
      resolve();
    });
  });
  return httpServer;
}

export const serverReady = startServer();
