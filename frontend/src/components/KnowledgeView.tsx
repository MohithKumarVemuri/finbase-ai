import { useEffect, useState } from "react";
import { BookOpen, AlertCircle } from "lucide-react";
import { fetchKnowledge } from "../lib/api";
import type { KnowledgeResponse } from "../types/api";

export function KnowledgeView() {
  const [data, setData] = useState<KnowledgeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchKnowledge()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load knowledge base"))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="p-8 text-sm text-[#5A6B82]">Loading indexed knowledge base...</div>;
  }

  if (error || !data) {
    return (
      <div className="p-8">
        <div className="flex items-center gap-2 text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg p-4">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error || "Knowledge base unavailable."}</span>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E5E2DC] pb-4">
        <div>
          <h2 className="text-lg font-semibold text-[#0F1E36] flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-[#0D7377]" />
            Indexed Policy Corpus
          </h2>
          <p className="text-xs text-[#5A6B82] mt-1">
            Corpus version <span className="font-mono">{data.corpus_version}</span> ·{" "}
            {data.documents.length} PDFs · {data.total_pages} pages · {data.total_chunks} chunks ·{" "}
            Mode: <span className="font-medium text-[#0F1E36]">{data.retrieval_mode}</span>
          </p>
        </div>
        <div className="text-xs bg-white border border-[#E5E2DC] px-3 py-1.5 rounded-lg text-[#5A6B82]">
          Encoder: <span className="font-mono text-[#0F1E36]">{data.embedding_model}</span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {data.documents.map((doc) => (
          <div
            key={doc.source_file}
            className="bg-white border border-[#E5E2DC] rounded-xl p-4 flex flex-col justify-between"
          >
            <div>
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span className="text-[11px] font-medium uppercase tracking-wider text-[#0D7377] bg-[#E6F4F4] px-2 py-0.5 rounded">
                  {doc.category.replace(/_/g, " ")}
                </span>
                <span className="font-mono text-xs text-[#5A6B82]">{doc.source_file}</span>
              </div>
              <h3 className="text-sm font-semibold text-[#0F1E36] leading-snug">
                {doc.document_title}
              </h3>
              <p className="text-xs text-[#5A6B82] mt-1">
                Code: <span className="font-mono">{doc.document_code}</span> · Effective: {doc.effective_date}
              </p>
            </div>
            <div className="mt-4 pt-3 border-t border-[#E5E2DC] flex items-center justify-between text-xs text-[#5A6B82]">
              <span>{doc.page_count} pages</span>
              <span>{doc.chunk_count} indexed chunks</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
