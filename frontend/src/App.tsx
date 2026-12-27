import { FormEvent, useRef, useState } from "react";
import { AlertTriangle, HelpCircle, Loader2, PlusCircle, Send, ShieldCheck } from "lucide-react";
import { EvidencePanel } from "./components/EvidencePanel";
import { KnowledgeView } from "./components/KnowledgeView";
import { EvaluationView } from "./components/EvaluationView";
import { ApiError, sendChat } from "./lib/api";
import type { ChatResponse, HistoryTurn, SourceItem } from "./types/api";

interface ThreadMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: ChatResponse;
  error?: string;
}

const STARTER_TOPICS = [
  { label: "Fixed Deposits", query: "What is the interest rate for senior citizens on a 1-year Fixed Deposit?" },
  { label: "UPI & Refunds", query: "What is the UPI transfer limit during the first 24 hours after resetting my PIN?" },
  { label: "Credit Cards", query: "What is the annual fee for the FinBase Luxe Credit Card and how can it be waived?" },
  { label: "Savings Account", query: "If my savings balance is ₹5,00,000, how is interest calculated?" },
  { label: "Personal Loans", query: "What is the foreclosure charge if I close my personal loan in 18 months?" },
  { label: "KYC & Security", query: "What documents and prerequisites are required for Video KYC?" },
];

export function App() {
  const [tab, setTab] = useState<"chat" | "knowledge" | "evaluation">("chat");
  const [messages, setMessages] = useState<ThreadMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeSource, setActiveSource] = useState<SourceItem | null>(null);
  const [activeAllSources, setActiveAllSources] = useState<SourceItem[]>([]);
  const lastQueryRef = useRef<string>("");

  const historyForApi: HistoryTurn[] = messages
    .filter((m) => !m.error)
    .slice(-8)
    .map((m) => ({ role: m.role, content: m.content }));

  async function submitQuestion(questionText: string) {
    const trimmed = questionText.trim();
    if (!trimmed || loading) return;

    lastQueryRef.current = trimmed;
    const userMsg: ThreadMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const resp = await sendChat(trimmed, historyForApi);
      const botMsg: ThreadMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: resp.answer,
        response: resp,
      };
      setMessages((prev) => [...prev, botMsg]);
      if (resp.sources.length > 0) {
        setActiveSource(resp.sources[0]);
        setActiveAllSources(resp.sources);
      }
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? `${err.message} (${err.errorCode})`
          : "Unable to reach the FinBase backend service.";
      setMessages((prev) => [
        ...prev,
        { id: `e-${Date.now()}`, role: "assistant", content: "", error: msg },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function handleFormSubmit(e: FormEvent) {
    e.preventDefault();
    void submitQuestion(input);
  }

  function handleNewChat() {
    setMessages([]);
    setActiveSource(null);
    setActiveAllSources([]);
    setInput("");
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-[#0F1E36]">
      {/* Header */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-[#E5E2DC] px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-[#0D7377] text-white flex items-center justify-center font-bold text-sm">
            FB
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-semibold tracking-tight text-[#0F1E36]">FinBase AI</h1>
              <span className="text-[11px] font-medium bg-[#F2EFE9] text-[#5A6B82] px-2 py-0.5 rounded">
                Policy Demo
              </span>
            </div>
            <p className="text-[11px] text-[#5A6B82]">
              Grounded in supplied FinBase PDFs · Not live banking or financial advice
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-1.5" aria-label="Primary navigation">
          {(["chat", "knowledge", "evaluation"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTab(t)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition-colors ${
                tab === t
                  ? "bg-[#0F1E36] text-white"
                  : "text-[#5A6B82] hover:bg-[#F2EFE9] hover:text-[#0F1E36]"
              }`}
            >
              {t === "chat" ? "Assistant" : t === "knowledge" ? "Knowledge Base" : "Evaluation"}
            </button>
          ))}
          {tab === "chat" && (
            <button
              type="button"
              onClick={handleNewChat}
              className="ml-2 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-[#E5E2DC] bg-white hover:bg-[#F2EFE9] text-[#0F1E36]"
            >
              <PlusCircle className="w-3.5 h-3.5 text-[#0D7377]" />
              New chat
            </button>
          )}
        </nav>
      </header>

      {/* Body */}
      {tab === "knowledge" && <KnowledgeView />}
      {tab === "evaluation" && <EvaluationView />}
      {tab === "chat" && (
        <div className="flex-1 flex min-h-0">
          {/* Main Chat Column */}
          <main className="flex-1 flex flex-col max-w-4xl mx-auto w-full px-4 sm:px-6 py-5">
            <div className="flex-1 overflow-y-auto space-y-5 pb-4">
              {messages.length === 0 ? (
                <div className="py-8 space-y-6">
                  <div className="bg-white border border-[#E5E2DC] rounded-2xl p-6">
                    <div className="flex items-center gap-2 text-[#0D7377] text-xs font-semibold uppercase tracking-wider mb-2">
                      <ShieldCheck className="w-4 h-4" />
                      <span>Policy-Grounded Customer Support</span>
                    </div>
                    <h2 className="text-xl font-semibold text-[#0F1E36]">
                      Ask about FinBase products, fees, limits, or compliance
                    </h2>
                    <p className="text-sm text-[#5A6B82] mt-1.5 leading-relaxed">
                      Every answer is retrieved from the six supplied FinBase policy manuals with verifiable page and section citations. If a topic is unsupported or missing, the assistant will tell you clearly.
                    </p>
                  </div>

                  <div>
                    <div className="text-xs font-medium text-[#5A6B82] mb-2.5">
                      Starter Topics
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {STARTER_TOPICS.map((topic) => (
                        <button
                          key={topic.label}
                          type="button"
                          onClick={() => void submitQuestion(topic.query)}
                          className="text-left bg-white border border-[#E5E2DC] hover:border-[#0D7377] rounded-xl p-3.5 transition-colors"
                        >
                          <div className="text-xs font-semibold text-[#0D7377]">{topic.label}</div>
                          <div className="text-xs text-[#0F1E36] mt-1 line-clamp-2">{topic.query}</div>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                messages.map((m) => (
                  <div
                    key={m.id}
                    className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                  >
                    {m.role === "user" ? (
                      <div className="max-w-[85%] bg-[#0F1E36] text-white rounded-2xl rounded-br-sm px-4 py-2.5 text-sm leading-relaxed">
                        {m.content}
                      </div>
                    ) : m.error ? (
                      <div className="max-w-[90%] bg-red-50 border border-red-200 rounded-2xl p-4 text-xs text-red-800 space-y-2">
                        <div className="flex items-center gap-2 font-semibold">
                          <AlertTriangle className="w-4 h-4 shrink-0" />
                          <span>Service Error</span>
                        </div>
                        <p>{m.error}</p>
                        <button
                          type="button"
                          onClick={() => void submitQuestion(lastQueryRef.current)}
                          className="px-2.5 py-1 rounded bg-white border border-red-200 text-red-800 font-medium hover:bg-red-100"
                        >
                          Retry last question
                        </button>
                      </div>
                    ) : (
                      <div className="max-w-[92%] bg-white border border-[#E5E2DC] rounded-2xl rounded-bl-sm p-4 space-y-3 shadow-xs">
                        {m.response && (
                          <div className="flex flex-wrap items-center gap-2">
                            {m.response.status !== "answered" && (
                              <div
                                className={`inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-0.5 rounded-full ${
                                  m.response.status === "clarification"
                                    ? "bg-amber-50 text-amber-800 border border-amber-200"
                                    : m.response.status === "not_found"
                                    ? "bg-[#F2EFE9] text-[#5A6B82]"
                                    : "bg-teal-50 text-[#0D7377]"
                                }`}
                              >
                                <HelpCircle className="w-3 h-3" />
                                <span className="capitalize">{m.response.status.replace("_", " ")}</span>
                              </div>
                            )}
                            {m.response.confidence && m.response.status === "answered" && (
                              <span
                                className={`inline-flex items-center text-[11px] font-medium px-2 py-0.5 rounded-full ${
                                  m.response.confidence === "high"
                                    ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                                    : m.response.confidence === "medium"
                                    ? "bg-amber-50 text-amber-800 border border-amber-200"
                                    : "bg-[#F2EFE9] text-[#5A6B82]"
                                }`}
                              >
                                {m.response.confidence === "high"
                                  ? "High confidence"
                                  : m.response.confidence === "medium"
                                  ? "Medium confidence"
                                  : "Low confidence"}
                              </span>
                            )}
                            {m.response.cached && (
                              <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-[#F2EFE9] text-[#5A6B82]">
                                Cached
                              </span>
                            )}
                            {m.response.latency_ms != null && (
                              <span className="text-[11px] text-[#8A97A8] ml-auto">
                                {Math.round(m.response.latency_ms)} ms
                              </span>
                            )}
                          </div>
                        )}

                        {m.response && m.response.claims.length > 0 ? (
                          <ul className="space-y-2 text-sm leading-relaxed text-[#0F1E36]">
                            {m.response.claims.map((cl, idx) => (
                              <li key={idx} className="flex flex-wrap items-baseline gap-1.5">
                                <span>{cl.text}</span>
                                <span className="inline-flex items-center gap-1">
                                  {cl.source_ids.map((sid) => {
                                    const sIdx = m.response!.sources.findIndex((s) => s.id === sid);
                                    if (sIdx < 0) return null;
                                    const srcObj = m.response!.sources[sIdx];
                                    return (
                                      <button
                                        key={sid}
                                        type="button"
                                        onClick={() => {
                                          setActiveSource(srcObj);
                                          setActiveAllSources(m.response!.sources);
                                        }}
                                        className="font-mono text-[11px] text-[#0D7377] bg-[#E6F4F4] hover:bg-[#0D7377] hover:text-white px-1.5 py-0.5 rounded transition-colors"
                                        title={`${srcObj.document} (Page ${srcObj.page_start})`}
                                      >
                                        [{sIdx + 1}]
                                      </button>
                                    );
                                  })}
                                </span>
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <p className="text-sm leading-relaxed text-[#0F1E36] whitespace-pre-wrap">
                            {m.content}
                          </p>
                        )}

                        {m.response && m.response.sources.length > 0 && (
                          <div className="pt-2.5 border-t border-[#F2EFE9] flex flex-wrap items-center gap-1.5">
                            <span className="text-[11px] text-[#5A6B82] mr-1">Sources:</span>
                            {m.response.sources.map((src, idx) => (
                              <button
                                key={src.id}
                                type="button"
                                onClick={() => {
                                  setActiveSource(src);
                                  setActiveAllSources(m.response!.sources);
                                }}
                                className="text-[11px] bg-[#FAF9F6] hover:bg-[#E6F4F4] border border-[#E5E2DC] rounded px-2 py-0.5 text-[#0F1E36]"
                              >
                                [{idx + 1}] {src.document} · Sec {src.subsection || src.section || "—"} · p.{src.page_start}
                                {src.relevance_score != null && (
                                  <span className="ml-1 text-[#0D7377] font-medium">
                                    ({Math.round(src.relevance_score * 100)}%)
                                  </span>
                                )}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))
              )}

              {loading && (
                <div className="flex items-center gap-2 text-xs text-[#5A6B82] bg-white border border-[#E5E2DC] rounded-xl px-4 py-3 w-fit">
                  <Loader2 className="w-4 h-4 animate-spin text-[#0D7377]" />
                  <span>Retrieving policy evidence and generating grounded answer...</span>
                </div>
              )}
            </div>

            {/* Composer */}
            <form onSubmit={handleFormSubmit} className="pt-3 border-t border-[#E5E2DC]">
              <div className="flex items-center gap-2 bg-white border border-[#D6D2CA] focus-within:border-[#0D7377] rounded-xl p-2 shadow-xs">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask a question about FinBase policies (do not enter PAN, Aadhaar, OTP, or PIN)..."
                  aria-label="Ask a FinBase policy question"
                  maxLength={1000}
                  disabled={loading}
                  className="flex-1 bg-transparent px-2 py-1.5 text-sm text-[#0F1E36] placeholder-[#8A97A8] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={loading || !input.trim()}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#0D7377] hover:bg-[#0A5C60] disabled:opacity-40 text-white text-xs font-medium transition-colors"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>Send</span>
                </button>
              </div>
            </form>
          </main>

          {/* Evidence Side Panel / Mobile Drawer */}
          <EvidencePanel
            source={activeSource}
            allSources={activeAllSources}
            onSelectSource={setActiveSource}
            onClose={() => setActiveSource(null)}
          />
        </div>
      )}
    </div>
  );
}

export default App;
