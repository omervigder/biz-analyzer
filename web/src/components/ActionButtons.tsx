"use client";

import toast from "react-hot-toast";

interface ActionButtonsProps {
  actions: Array<{ label: string; action_id: string }>;
}

export function ActionButtons({ actions }: ActionButtonsProps) {
  const handleAction = (action: { label: string; action_id: string }) => {
    // Stub: toast + console.log only (no backend call in v1)
    console.log("Action triggered:", action);
    toast.success(`Action queued (mock): ${action.label}`);
  };

  return (
    <div className="mt-3 flex flex-wrap gap-2">
      {actions.map((action, i) => (
        <button
          key={i}
          onClick={() => handleAction(action)}
          className="px-3 py-1.5 text-xs font-medium text-brand-700 bg-brand-50
                     border border-brand-200 rounded-md
                     hover:bg-brand-100 hover:border-brand-300
                     transition-colors"
        >
          {action.label}
        </button>
      ))}
    </div>
  );
}
