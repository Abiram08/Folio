"use client";

import { KeyRoundIcon } from "lucide-react";
import { type ChangeEvent, type FormEvent, useCallback, useState } from "react";
import useSWR from "swr";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { SidebarMenuButton } from "@/components/ui/sidebar";
import { KEY_PATTERN, maskKey, setLlmKey, useLlmKey } from "@/lib/llm-key";
import { fetcher } from "@/lib/utils";

export const USAGE_URL = `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/api/rag/usage`;

type Totals = {
  cost_usd: number;
  input_tokens: number;
  output_tokens: number;
  questions: number;
};

type Usage = {
  limits: { questions_per_day: number; questions_per_day_own_key: number };
  model: string;
  own_key: { today: Totals; total: Totals };
  server_key: boolean;
};

const tokens = new Intl.NumberFormat("en", { notation: "compact" });

function money(usd: number) {
  return usd < 0.01 && usd > 0 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(2)}`;
}

function UsageTable({ usage }: { usage: Usage }) {
  const rows: [string, Totals][] = [
    ["Today", usage.own_key.today],
    ["All time", usage.own_key.total],
  ];
  return (
    <div className="space-y-1.5">
      <p className="font-medium text-[13px]">Used with your key</p>
      <table className="w-full text-[12px] tabular-nums">
        <thead className="text-muted-foreground">
          <tr className="text-left">
            <th className="py-1 font-normal" />
            <th className="py-1 text-right font-normal">Questions</th>
            <th className="py-1 text-right font-normal">Tokens in</th>
            <th className="py-1 text-right font-normal">Tokens out</th>
            <th className="py-1 text-right font-normal">Cost</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, t]) => (
            <tr className="border-border/50 border-t" key={label}>
              <td className="py-1.5">{label}</td>
              <td className="py-1.5 text-right">{t.questions}</td>
              <td className="py-1.5 text-right">
                {tokens.format(t.input_tokens)}
              </td>
              <td className="py-1.5 text-right">
                {tokens.format(t.output_tokens)}
              </td>
              <td className="py-1.5 text-right">{money(t.cost_usd)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-[11px] text-muted-foreground">
        Estimated from token counts at {usage.model} prices, for this account.
        Your Anthropic Console shows the exact bill.
      </p>
    </div>
  );
}

export function ApiKeyButton() {
  const key = useLlmKey();
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  const { data: usage } = useSWR<Usage>(USAGE_URL, fetcher, {
    revalidateOnFocus: false,
  });

  const save = useCallback(
    (e: FormEvent) => {
      e.preventDefault();
      const value = draft.trim();
      if (!KEY_PATTERN.test(value)) {
        setError("Anthropic API keys start with sk-ant-.");
        return;
      }
      setLlmKey(value);
      setDraft("");
      setError("");
    },
    [draft]
  );
  const openDialog = useCallback(() => setOpen(true), []);
  const removeKey = useCallback(() => setLlmKey(""), []);
  const onDraft = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => setDraft(e.target.value),
    []
  );

  const spent = usage?.own_key.total.cost_usd ?? 0;
  let hint = "";
  if (key) {
    hint = money(spent);
  } else if (usage && !usage.server_key) {
    hint = "search only";
  }

  return (
    <>
      <SidebarMenuButton
        className="h-8 rounded-lg px-2 text-[13px] text-sidebar-foreground/70 hover:text-sidebar-foreground"
        data-testid="api-key-button"
        onClick={openDialog}
      >
        <KeyRoundIcon className="size-4" />
        <span>{key ? "Your API key" : "Add API key"}</span>
        {hint ? (
          <span className="ml-auto text-[11px] text-sidebar-foreground/50 tabular-nums">
            {hint}
          </span>
        ) : null}
      </SidebarMenuButton>

      <Dialog onOpenChange={setOpen} open={open}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Your Anthropic API key</DialogTitle>
            <DialogDescription>
              Folio answers with Claude Haiku. With your own key, answers bill
              your Anthropic account, usually well under a cent per question.
              {usage && !usage.server_key
                ? " Without one, Folio shows the matching passages but can't write answers."
                : ""}
            </DialogDescription>
          </DialogHeader>

          {key ? (
            <div className="flex items-center justify-between gap-3 rounded-lg border border-border/60 px-3 py-2">
              <code className="truncate text-[12px]">{maskKey(key)}</code>
              <Button
                onClick={removeKey}
                size="sm"
                type="button"
                variant="outline"
              >
                Remove
              </Button>
            </div>
          ) : (
            <form className="space-y-2" onSubmit={save}>
              <div className="flex gap-2">
                <Input
                  aria-invalid={Boolean(error)}
                  aria-label="Anthropic API key"
                  autoComplete="off"
                  onChange={onDraft}
                  placeholder="sk-ant-..."
                  spellCheck={false}
                  type="password"
                  value={draft}
                />
                <Button type="submit">Save</Button>
              </div>
              {error ? (
                <p className="text-[12px] text-destructive">{error}</p>
              ) : null}
              <p className="text-[12px] text-muted-foreground">
                Get one at{" "}
                <a
                  className="underline underline-offset-2"
                  href="https://console.anthropic.com/settings/keys"
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  console.anthropic.com
                </a>
                . Setting a monthly spend limit there is a good idea.
              </p>
            </form>
          )}

          <p className="rounded-lg bg-muted/60 px-3 py-2 text-[12px] text-muted-foreground">
            Your key stays in this browser. It is sent with each question over
            HTTPS, used for that one request, and never saved on our servers.
          </p>

          {usage && (key || usage.own_key.total.questions > 0) ? (
            <UsageTable usage={usage} />
          ) : null}
        </DialogContent>
      </Dialog>
    </>
  );
}
