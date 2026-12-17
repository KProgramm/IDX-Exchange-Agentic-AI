// IDX WhatsApp bridge: claims the owner's WhatsApp direct messages with before_dispatch, posts them to the
// local webhook (whatsapp/server.py), and sends the webhook's reply as the final answer. The agent never runs
// for these messages. Everything else (other channels, groups, other senders) is left untouched.
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";

const FALLBACK = "Sorry, I hit an issue. Please try again.";

// "+1 (555) 123-4567", "15551234567@s.whatsapp.net", "15551234567:12@s.whatsapp.net" -> "15551234567"
const digitsOf = (id) => String(id ?? "").split("@")[0].split(":")[0].replace(/\D/g, "");
const mask = (id) => { const d = digitsOf(id); return d.length > 4 ? `***${d.slice(-4)}` : "***"; };

export default definePluginEntry({
  id: "idx-whatsapp-bridge",
  name: "IDX WhatsApp Bridge",
  description: "Routes the owner's WhatsApp DMs to the local real estate webhook.",
  register(api) {
    const cfg = api.pluginConfig ?? {};
    const url = new URL(cfg.webhookUrl ?? "http://127.0.0.1:8765/message");
    const owner = digitsOf(cfg.allowedSender);
    const timeoutMs = cfg.timeoutMs ?? 90000;

    // The shared secret is sent with every request, so refuse to start if it could leave this machine.
    if (!["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)) {
      api.logger.error(`idx-whatsapp-bridge: refusing non-local webhookUrl host "${url.hostname}"`);
      return;
    }
    if (!owner || !cfg.secret) {
      api.logger.error("idx-whatsapp-bridge: allowedSender and secret are required; hook not registered");
      return;
    }

    api.on("before_dispatch", async (event, ctx) => {
      const channel = event.channel ?? ctx.channelId;
      if (channel !== "whatsapp") return; // not ours: normal handling
      if (event.isGroup) return; // groups are blocked by groupPolicy; never answer them here either

      const sender = event.senderId ?? ctx.senderId;
      if (digitsOf(sender) !== owner) {
        // Fail closed. dmPolicy should already have stopped other senders, so this means either a policy
        // slip or a sender-id format we don't recognise. Say nothing to the sender, and tell the log.
        api.logger.warn(`idx-whatsapp-bridge: ignored a WhatsApp DM from ${mask(sender)} (not the owner)`);
        return { handled: true };
      }

      const text = (event.body ?? event.content ?? "").trim();
      try {
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Webhook-Secret": cfg.secret },
          body: JSON.stringify({ message: text, user_id: `whatsapp:${owner}` }),
          signal: AbortSignal.timeout(timeoutMs),
        });
        if (!res.ok) throw new Error(`webhook returned HTTP ${res.status}`);
        const { reply } = await res.json();
        return { handled: true, text: typeof reply === "string" && reply ? reply : FALLBACK };
      } catch (err) {
        // Webhook down or slow: answer with the fixed apology instead of letting the general agent improvise.
        api.logger.error(`idx-whatsapp-bridge: webhook call failed: ${err?.name ?? "Error"}: ${err?.message ?? err}`);
        return { handled: true, text: FALLBACK };
      }
    });
  },
});
