import { useEffect } from 'react';

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel: string;
  destructive?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel,
  destructive = true,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onCancel();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onCancel]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-dialog-title"
      onClick={onCancel}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md border border-[#bdbdbd] bg-white p-5 dark:border-[#3a3f47] dark:bg-[#22252a]"
      >
        <h2 id="confirm-dialog-title" className="text-sm font-semibold text-[#111111] dark:text-[#f0f0f0]">
          {title}
        </h2>

        <p className="mt-2 text-[13px] leading-relaxed text-[#444444] dark:text-[#b5bcc5]">
          {description}
        </p>

        <div className="mt-5 flex items-center justify-end gap-2">
          <button
            type="button"
            autoFocus
            onClick={onCancel}
            className="min-h-[36px] rounded-[2px] border border-[#c4c4c4] bg-[#f4f4f4] px-3.5 py-1.5 text-xs font-medium text-[#1a1a1a] hover:bg-[#e8e8e8] dark:border-[#3d424a] dark:bg-[#2b2f36] dark:text-[#e6e6e6] dark:hover:bg-[#353a42] whitespace-nowrap cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            className={`min-h-[36px] rounded-[2px] px-3.5 py-1.5 text-xs font-medium text-white whitespace-nowrap cursor-pointer ${
              destructive
                ? 'bg-[#c92a2a] hover:bg-[#a61e1e]'
                : 'bg-[#1793d1] hover:bg-[#137cb1]'
            }`}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
