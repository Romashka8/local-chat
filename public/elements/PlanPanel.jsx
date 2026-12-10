import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";

const STATUS_LABELS = {
  draft: "Черновик",
  awaiting_approval: "Ожидает подтверждения",
  running: "Выполняется",
  completed: "Завершён",
  failed: "Ошибка",
  cancelled: "Отменён",
  pending: "Ожидает",
  blocked: "Заблокирован",
  skipped: "Пропущен",
};

const STATUS_STYLES = {
  completed: "bg-green-100 text-green-800 dark:bg-green-950 dark:text-green-200",
  running: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-200",
  failed: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-200",
  cancelled: "bg-muted text-muted-foreground",
  blocked: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-200",
  skipped: "bg-muted text-muted-foreground",
  awaiting_approval: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-200",
  pending: "bg-muted text-muted-foreground",
};

export default function PlanPanel() {
  const [busy, setBusy] = useState("");
  const [revision, setRevision] = useState("");
  const [error, setError] = useState("");
  const plan = props.plan || {};
  const steps = plan.steps || [];
  const completed = steps.filter((step) => step.status === "completed").length;

  useEffect(() => {
    setBusy("");
    setError("");
  }, [plan.version, plan.status]);

  const act = async (name, payload = {}) => {
    setBusy(name);
    setError("");
    try {
      const result = await callAction({
        name,
        payload: { plan_id: plan.id, version: plan.version, ...payload },
      });
      if (!result?.success) setError("Операция не выполнена. Обнови чат и повтори.");
    } catch (e) {
      setError(String(e?.message || e));
    } finally {
      setBusy("");
    }
  };

  return (
    <div className="w-full max-w-3xl rounded-xl border border-border bg-card p-4 text-card-foreground shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-xs text-muted-foreground">План · редакция {plan.revision || 1}</div>
          <div className="mt-1 text-base font-semibold">{plan.title || "План выполнения"}</div>
          {plan.objective && <div className="mt-1 text-sm text-muted-foreground">{plan.objective}</div>}
        </div>
        <span className={`rounded-md px-2 py-1 text-xs ${STATUS_STYLES[plan.status] || "bg-muted"}`}>
          {STATUS_LABELS[plan.status] || plan.status}
        </span>
      </div>

      <div className="mt-3 h-2 overflow-hidden rounded-full bg-muted">
        <div className="h-full bg-primary transition-all" style={{ width: `${steps.length ? completed * 100 / steps.length : 0}%` }} />
      </div>
      <div className="mt-1 text-xs text-muted-foreground">Выполнено {completed} из {steps.length}</div>

      <ol className="mt-4 space-y-3">
        {steps.map((step, index) => (
          <li key={step.id} className="rounded-lg border border-border p-3">
            <div className="flex items-start justify-between gap-3">
              <div className="text-sm font-medium">{index + 1}. {step.title}</div>
              <span className={`shrink-0 rounded px-2 py-0.5 text-xs ${STATUS_STYLES[step.status] || "bg-muted"}`}>
                {STATUS_LABELS[step.status] || step.status}
              </span>
            </div>
            <div className="mt-1 text-sm text-muted-foreground">{step.description}</div>
            <div className="mt-2 text-xs"><b>Критерий:</b> {step.completion_criteria}</div>
            {step.result && <div className="mt-2 whitespace-pre-wrap text-xs"><b>Результат:</b> {step.result}</div>}
            {step.error && <div className="mt-2 whitespace-pre-wrap text-xs text-destructive"><b>Ошибка:</b> {step.error}</div>}
          </li>
        ))}
      </ol>

      {plan.error && <div className="mt-3 rounded-md bg-destructive/10 p-2 text-sm text-destructive">{plan.error}</div>}
      {error && <div className="mt-3 text-sm text-destructive">{error}</div>}

      {plan.status === "awaiting_approval" && (
        <div className="mt-4 space-y-3">
          <textarea
            value={revision}
            onChange={(event) => setRevision(event.target.value)}
            placeholder="Что изменить в плане (необязательно)"
            className="min-h-20 w-full rounded-md border border-input bg-background p-2 text-sm"
            disabled={!!busy}
          />
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => act("plan_approve")} disabled={!!busy}>Подтвердить и выполнить</Button>
            <Button variant="outline" onClick={() => act("plan_revise", { request: revision })} disabled={!!busy || !revision.trim()}>Изменить план</Button>
            <Button variant="ghost" onClick={() => act("plan_cancel")} disabled={!!busy}>Отменить</Button>
          </div>
        </div>
      )}
      {plan.status === "running" && (
        <div className="mt-4"><Button variant="destructive" onClick={() => act("plan_cancel")} disabled={!!busy}>Остановить после текущей операции</Button></div>
      )}
      {plan.status === "failed" && (
        <div className="mt-4">
          <Button variant="outline" onClick={() => act("plan_revise", { request: revision || "Пересоставь невыполненную часть с учётом ошибки." })} disabled={!!busy}>Пересмотреть оставшиеся шаги</Button>
        </div>
      )}
    </div>
  );
}
