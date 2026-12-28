/** Folio's mark: an open book whose right page carries a bookmark, for "cited page". */
export function FolioMark({ className }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      className={className}
      fill="none"
      viewBox="0 0 32 32"
      xmlns="http://www.w3.org/2000/svg"
    >
      <path
        d="M16 8.5C12.6 6.3 8.4 5.6 4 6.4v17.4c4.4-.8 8.6-.1 12 2.1V8.5Z"
        fill="currentColor"
      />
      <path
        d="M16 8.5c3.4-2.2 7.6-2.9 12-2.1v17.4c-4.4-.8-8.6-.1-12 2.1V8.5Z"
        fill="currentColor"
        opacity=".55"
      />
      <path d="M20.5 6.3v9.2l2.25-1.7 2.25 1.7V6.1" fill="#F59E0B" />
    </svg>
  );
}

export function FolioLogo({ className }: { className?: string }) {
  return (
    <span className={`flex items-center gap-2 ${className ?? ""}`}>
      <FolioMark className="size-7" />
      <span className="font-semibold text-[17px] tracking-tight">Folio</span>
    </span>
  );
}
