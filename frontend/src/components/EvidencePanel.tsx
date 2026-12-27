import { FileText, X } from "lucide-react";
import type { SourceItem } from "../types/api";

interface EvidencePanelProps {
  source: SourceItem | null;
  allSources: SourceItem[];
  onSelectSource: (src: SourceItem) => void;
  onClose: () => void;
}

export function EvidencePanel({
  source,
  allSources,
  onSelectSource,
  onClose,
}: EvidencePanelProps) {
  if (!source) {
    return (
      <aside className="hidden lg:flex lg:w-96 flex-col border-l border-[#E5E2DC] bg-white p-6 text-sm text-[#5A6B82]">
        <div className="flex items-center gap-2 text-[#0F1E36] font-semibold mb-2">
          <FileText className="w-4 h-4 text-[#0D7377]" />
          <span>Source Evidence</span>
        </div>
        <p className="leading-relaxed">
          Click any numbered citation badge (e.g., <span className="font-mono text-xs bg-[#F2EFE9] px-1.5 py-0.5 rounded">[1]</span>) in an assistant response to inspect the exact policy document, section, page number, and verified excerpt.
        </p>
      </aside>
    );
  }

  const pageLabel =
    source.page_start === source.page_end
      ? `Page ${source.page_start}`
      : `Pages ${source.page_start}–${source.page_end}`;

  const secLabel = source.subsection || source.section || "General";

  return (
    <aside
      aria-label="Source evidence details"
      className="fixed inset-x-0 bottom-0 z-40 max-h-[75vh] overflow-y-auto border-t border-[#E5E2DC] bg-white p-5 shadow-xl lg:static lg:z-auto lg:max-h-none lg:w-96 lg:border-t-0 lg:border-l lg:shadow-none"
    >
      <div className="flex items-start justify-between gap-3 mb-4">
        <div>
          <span className="inline-block text-[11px] font-medium uppercase tracking-wider text-[#0D7377] bg-[#E6F4F4] px-2 py-0.5 rounded">
            {source.category.replace(/_/g, " ")}
          </span>
          <h2 className="mt-1.5 text-sm font-semibold text-[#0F1E36] leading-snug">
            {source.document_title}
          </h2>
          <p className="text-xs text-[#5A6B82] mt-0.5">
            {source.document} · {source.document_code}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close evidence panel"
          className="p-1.5 rounded-md text-[#5A6B82] hover:bg-[#F2EFE9] hover:text-[#0F1E36]"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded-lg p-3 mb-4">
        <div>
          <div className="text-[#5A6B82]">Section</div>
          <div className="font-medium text-[#0F1E36]">
            Sec {secLabel}{source.heading ? `: ${source.heading}` : ""}
          </div>
        </div>
        <div>
          <div className="text-[#5A6B82]">Location</div>
          <div className="font-medium text-[#0F1E36]">{pageLabel}</div>
        </div>
        <div>
          <div className="text-[#5A6B82]">Type</div>
          <div className="font-medium text-[#0F1E36] capitalize">{source.content_type}</div>
        </div>
        <div>
          <div className="text-[#5A6B82]">Chunk ID</div>
          <div className="font-mono text-[11px] text-[#0F1E36] truncate">{source.id}</div>
        </div>
        {source.relevance_score != null && (
          <div className="col-span-2 pt-1 border-t border-[#E5E2DC] flex items-center justify-between">
            <span className="text-[#5A6B82]">Retrieval Relevance</span>
            <span className="font-semibold text-[#0D7377]">
              {Math.round(source.relevance_score * 100)}%
            </span>
          </div>
        )}
      </div>

      {source.policy_codes.length > 0 && (
        <div className="mb-4">
          <div className="text-xs font-medium text-[#5A6B82] mb-1.5">Referenced Codes</div>
          <div className="flex flex-wrap gap-1.5">
            {source.policy_codes.map((code) => (
              <span
                key={code}
                className="font-mono text-[11px] bg-[#F2EFE9] text-[#0F1E36] px-2 py-0.5 rounded"
              >
                {code}
              </span>
            ))}
          </div>
        </div>
      )}

      <div>
        <div className="text-xs font-medium text-[#5A6B82] mb-1.5">Verified Excerpt</div>
        <div className="text-xs leading-relaxed text-[#0F1E36] bg-[#FAF9F6] border border-[#E5E2DC] rounded-lg p-3 whitespace-pre-wrap">
          {source.excerpt}
        </div>
      </div>

      {allSources.length > 1 && (
        <div className="mt-5 pt-4 border-t border-[#E5E2DC]">
          <div className="text-xs font-medium text-[#5A6B82] mb-2">
            All Cited Sources ({allSources.length})
          </div>
          <div className="flex flex-wrap gap-1.5">
            {allSources.map((s, idx) => (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectSource(s)}
                className={`text-xs px-2.5 py-1 rounded-md border transition-colors ${
                  s.id === source.id
                    ? "bg-[#0D7377] text-white border-[#0D7377]"
                    : "bg-white text-[#0F1E36] border-[#E5E2DC] hover:bg-[#F2EFE9]"
                }`}
              >
                [{idx + 1}] {s.document} p.{s.page_start}
              </button>
            ))}
          </div>
        </div>
      )}
    </aside>
  );
}
