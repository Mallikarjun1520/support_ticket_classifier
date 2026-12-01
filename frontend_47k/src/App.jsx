
import { useEffect, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";


const STATUS_LABELS = { Auto_Classified: "Auto Classified", Human_Review: "Human Review", Resolved: "Resolved" };
function formatDate(value) {
  if (!value) return "—";
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? value : d.toLocaleString();
}
function ConfidenceBar({ value }) {
  const score = Math.max(0, Math.min(100, Number(value) || 0));
  const tone = score >= 80 ? "high" : score >= 65 ? "medium" : "low";
  return <div className="p2-confidence"><div className="p2-track"><div className={`p2-fill ${tone}`} style={{ width: `${score}%` }} /></div><span>{score.toFixed(2)}%</span></div>;
}
function exportTickets(rows) {
  const cols = [["ticket_id","Ticket ID"],["ticket_text","Ticket Description"],["predicted_category","Original Prediction"],["confidence","Confidence"],["runner_up_category","Runner-up Category"],["runner_up_confidence","Runner-up Confidence"],["corrected_category","Corrected Category"],["reviewer","Reviewer"],["reviewed_at","Reviewed At"],["status","Status"],["latency_ms","Latency (ms)"],["timestamp","Created At"]];
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const csv = [cols.map(c => q(c[1])).join(","), ...rows.map(r => cols.map(([k]) => q(r[k])).join(","))].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8;" }));
  const a = document.createElement("a"); a.href = url;
  a.download = `support-tickets-${new Date().toISOString().slice(0,10)}.csv`;
  a.click(); URL.revokeObjectURL(url);
}
function TicketDetails({ ticket, onClose }) {
  if (!ticket) return null;
  return <div className="p2-backdrop" onMouseDown={onClose}>
    <section className="p2-modal" role="dialog" aria-modal="true" onMouseDown={e => e.stopPropagation()}>
      <div className="result-heading"><div><p className="muted">TICKET DETAILS</p><h2>#{String(ticket.ticket_id || "").slice(0,8)}</h2><span className={`p2-status ${ticket.status || ""}`}>{STATUS_LABELS[ticket.status] || ticket.status}</span></div><button className="secondary" onClick={onClose}>Close ×</button></div>
      <div className="p2-detail-section"><h3>Customer issue</h3><p className="p2-ticket-text">{ticket.ticket_text || "Ticket description unavailable."}</p></div>
      <div className="p2-detail-grid">
        <div><small>Original prediction</small><strong>{ticket.predicted_category || "—"}</strong></div>
        <div><small>Model confidence</small><strong>{ticket.confidence ?? "—"}%</strong></div>
        <div><small>Runner-up</small><strong>{ticket.runner_up_category || "—"}</strong></div>
        <div><small>Runner-up confidence</small><strong>{ticket.runner_up_confidence ?? "—"}%</strong></div>
        <div><small>Inference latency</small><strong>{ticket.latency_ms ?? "—"} ms</strong></div>
        <div><small>Created at</small><strong>{formatDate(ticket.timestamp)}</strong></div>
        {ticket.status === "Resolved" && <><div><small>Corrected category</small><strong>{ticket.corrected_category || "—"}</strong></div><div><small>Reviewer</small><strong>{ticket.reviewer || "—"}</strong></div><div><small>Reviewed at</small><strong>{formatDate(ticket.reviewed_at)}</strong></div></>}
      </div>
      <p className="muted p2-full-id">Full ticket ID: {ticket.ticket_id}</p>
    </section>
  </div>;
}

function App() {
  const [ticket, setTicket] = useState("");
  const [result, setResult] = useState(null);
  const [tickets, setTickets] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [reviewTickets, setReviewTickets] = useState([]);
  const [reviewCategories, setReviewCategories] = useState({});
  const [reviewingId, setReviewingId] = useState(null);
  const [reviewMessage, setReviewMessage] = useState("");
  const [selectedTicket, setSelectedTicket] = useState(null);
  const [searchText, setSearchText] = useState("");
  const [statusFilter, setStatusFilter] = useState("All");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [sortBy, setSortBy] = useState("newest");
  const loadTickets = async () => {
    try {
      const response = await fetch(`${API}/tickets`);
      if (!response.ok) throw new Error("Could not load tickets");
      setTickets(await response.json());
    } catch (err) {
      setError("Unable to connect to the backend.");
    }
  };
  const loadReviewTickets = async () => {
  try {
    const response = await fetch(`${API}/tickets/review`);
    if (!response.ok) throw new Error("Could not load review tickets");

    setReviewTickets(await response.json());
  } catch (err) {
    setError("Unable to load human review tickets.");
  }
};
const categories = [
  "Access",
  "Administrative rights",
  "HR Support",
  "Hardware",
  "Internal Project",
  "Miscellaneous",
  "Purchase",
  "Storage",
];

const resolveTicket = async (ticketId) => {
  const correctedCategory = reviewCategories[ticketId];

  if (!correctedCategory) {
    setReviewMessage("Please select a corrected category.");
    return;
  }

  setReviewingId(ticketId);
  setReviewMessage("");

  try {
    const response = await fetch(
      `${API}/tickets/${ticketId}/review`,
      {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          corrected_category: correctedCategory,
          reviewer: "Admin",
        }),
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Review failed");
    }

    setReviewMessage("Ticket successfully resolved!");

    await Promise.all([
      loadTickets(),
      loadReviewTickets(),
    ]);

  } catch (err) {
    setReviewMessage(err.message);
  } finally {
    setReviewingId(null);
  }
};

  useEffect(() => {
  loadTickets();
  loadReviewTickets();
}, []);

  const classifyTicket = async () => {
    if (ticket.trim().length < 5) {
      setError("Please enter at least 5 characters.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: ticket }),
      });

      if (!response.ok) throw new Error("Prediction failed");

      const data = await response.json();
setResult(data);

await Promise.all([
  loadTickets(),
  loadReviewTickets()
]);
    } catch (err) {
      setError("Prediction failed. Check whether FastAPI is running.");
    } finally {
      setLoading(false);
    }
  };

  const total = tickets.length;
  const autoClassified = tickets.filter(
    (t) => t.status === "Auto_Classified"
  ).length;
  const humanReview = tickets.filter(
    (t) => t.status === "Human_Review"
  ).length;
  const resolvedTickets = tickets.filter(
  (ticket) => ticket.status === "Resolved"
);

  const avgLatency = total
    ? (
        tickets.reduce((sum, t) => sum + Number(t.latency_ms || 0), 0) /
        total
      ).toFixed(2)
    : "0.00";


  const filteredTickets = tickets.filter((t) => {
    const q = searchText.trim().toLowerCase();
    const searchMatch = !q || String(t.ticket_id || "").toLowerCase().includes(q) || String(t.ticket_text || "").toLowerCase().includes(q);
    return searchMatch && (statusFilter === "All" || t.status === statusFilter) && (categoryFilter === "All" || t.predicted_category === categoryFilter);
  }).sort((a, b) => {
    if (sortBy === "confidence-high") return Number(b.confidence || 0) - Number(a.confidence || 0);
    if (sortBy === "confidence-low") return Number(a.confidence || 0) - Number(b.confidence || 0);
    if (sortBy === "latency-high") return Number(b.latency_ms || 0) - Number(a.latency_ms || 0);
    if (sortBy === "latency-low") return Number(a.latency_ms || 0) - Number(b.latency_ms || 0);
    const da = new Date(a.timestamp || 0).getTime() || 0, db = new Date(b.timestamp || 0).getTime() || 0;
    return sortBy === "oldest" ? da - db : db - da;
  });
  const categoryCounts = categories.map(category => ({ category, count: tickets.filter(t => t.predicted_category === category).length })).sort((a,b) => b.count-a.count);
  const maxCategoryCount = Math.max(1, ...categoryCounts.map(x => x.count));
  const statusCounts = [
    { label: "Auto Classified", count: autoClassified, color: "#169b62" },
    { label: "Human Review", count: humanReview, color: "#d69a27" },
    { label: "Resolved", count: resolvedTickets.length, color: "#5376d1" },
  ];

  return (
    <div className="app">
    <style>{`
      .p2-toolbar{display:grid;grid-template-columns:2fr 1fr 1fr 1.3fr;gap:10px;margin:16px 0}
      .p2-toolbar input,.p2-toolbar select{width:100%;min-width:0;padding:10px;border:1px solid #dce2ea;border-radius:8px;background:#fff}
      .p2-confidence{display:flex;align-items:center;gap:8px;min-width:125px;font-size:12px}.p2-track{height:7px;flex:1;background:#e9edf2;border-radius:99px;overflow:hidden}
      .p2-fill{height:100%;border-radius:99px;background:#d69a27}.p2-fill.high{background:#169b62}.p2-fill.low{background:#dc6b53}
      .p2-clickable{cursor:pointer}.p2-clickable:hover{background:#f3f6fa}
      .p2-analytics{display:grid;grid-template-columns:1.2fr 1fr;gap:18px}.p2-analytics-card{border:1px solid #e6ebf1;border-radius:10px;padding:16px}
      .p2-bar-row{display:grid;grid-template-columns:125px 1fr 30px;gap:9px;align-items:center;margin:12px 0;font-size:13px}
      .p2-bar-bg{height:9px;background:#edf1f5;border-radius:99px;overflow:hidden}.p2-bar{height:100%;background:#5376d1;border-radius:99px}
      .p2-status-track{display:flex;height:12px;overflow:hidden;border-radius:99px;background:#edf1f5;margin:18px 0}.p2-status-track span{display:block}
      .p2-status-row{display:flex;justify-content:space-between;margin:13px 0;font-size:14px}
      .p2-backdrop{position:fixed;inset:0;z-index:1000;background:#10182799;display:flex;align-items:center;justify-content:center;padding:18px;overflow:auto}
      .p2-modal{background:#fff;width:min(720px,100%);max-height:90vh;overflow:auto;border-radius:14px;padding:24px;box-shadow:0 20px 60px #0003}
      .p2-detail-section{border-top:1px solid #e8edf2;margin-top:18px;padding-top:16px}.p2-ticket-text{white-space:pre-wrap;line-height:1.6}
      .p2-detail-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0}.p2-detail-grid div{display:flex;flex-direction:column;gap:5px;overflow-wrap:anywhere}
      .p2-detail-grid small{color:#718096}.p2-detail-grid strong{font-size:14px}.p2-status{display:inline-block;padding:5px 9px;border-radius:20px;background:#eef2f7;font-size:12px}
      .p2-status.Resolved{background:#e7f7ee;color:#147a49}.p2-status.Human_Review{background:#fff4dd;color:#94620a}.p2-status.Auto_Classified{background:#eaf1ff;color:#315ba8}
      .p2-full-id{overflow-wrap:anywhere;font-size:12px}
      @media(max-width:800px){.p2-toolbar{grid-template-columns:1fr 1fr}.p2-analytics{grid-template-columns:1fr}}
      @media(max-width:520px){.p2-toolbar{grid-template-columns:1fr}.p2-detail-grid{grid-template-columns:1fr}.p2-modal{padding:16px}}
    `}</style>

      <header className="topbar">
        <div>
          <h1>SupportIQ</h1>
          <p>AI-powered IT Support Ticket Classification</p>
        </div>
        <span className="model-tag">XLM-RoBERTa · 47K</span>
      </header>

      <main>
        <section className="stats-grid">
          <Stat title="Total Tickets" value={total} />
          <Stat title="Auto Classified" value={autoClassified} />
          <Stat title="Human Review" value={humanReview} />
          <Stat title="Avg. Latency" value={`${avgLatency} ms`} />
        </section>

        <section className="panel">
          <h2>Classify a Support Ticket</h2>
          <p className="muted">
            Enter a customer issue to predict its category.
          </p>

          <textarea
            value={ticket}
            onChange={(e) => setTicket(e.target.value)}
            placeholder="Example: Unable to access my company email account..."
          />

          {error && <p className="error">{error}</p>}

          <button onClick={classifyTicket} disabled={loading}>
            {loading ? "Analyzing ticket..." : "Classify Ticket"}
          </button>
        </section>

        {result && (
          <section className="panel result-panel">
            <div className="result-heading">
              <h2>Prediction Result</h2>
              <span className={
                result.status === "Human_Review" ? "review" : "success"
              }>
                {result.status.replace("_", " ")}
              </span>
            </div>

            <div className="prediction">
              <div>
                <p className="muted">Predicted Category</p>
                <h2>{result.predicted_category}</h2>
              </div>
              <div>
                <p className="muted">Confidence</p>
                <h2>{result.confidence}%</h2>
              </div>
            </div>

            <div className="confidence-track">
              <div style={{ width: `${result.confidence}%` }} />
            </div>

            <p>
              Runner-up: <strong>{result.runner_up?.label || "N/A"}</strong>
              {" · "}
              {result.runner_up?.confidence ?? 0}%
            </p>

            <p className="muted">
              Latency: {result.latency_ms} ms
            </p>
            <p className="muted">
              Ticket ID: {result.ticket_id}
            </p>
          </section>
        )}

        <section className="panel">
  <div className="result-heading">
    <div><h2>Recent Tickets</h2><p className="muted">Search, filter, sort and inspect ticket records.</p></div>
    <div>
      <button className="secondary" onClick={() => { loadTickets(); loadReviewTickets(); }}>Refresh</button>
      <button className="secondary" onClick={() => exportTickets(filteredTickets)} disabled={!filteredTickets.length}>Export CSV</button>
    </div>
  </div>
  <div className="p2-toolbar">
    <input type="search" value={searchText} onChange={e => setSearchText(e.target.value)} placeholder="Search ticket ID or description..." />
    <select value={statusFilter} onChange={e => setStatusFilter(e.target.value)}>
      <option value="All">All statuses</option><option value="Auto_Classified">Auto Classified</option><option value="Human_Review">Human Review</option><option value="Resolved">Resolved</option>
    </select>
    <select value={categoryFilter} onChange={e => setCategoryFilter(e.target.value)}>
      <option value="All">All categories</option>{categories.map(c => <option key={c} value={c}>{c}</option>)}
    </select>
    <select value={sortBy} onChange={e => setSortBy(e.target.value)}>
      <option value="newest">Newest first</option><option value="oldest">Oldest first</option>
      <option value="confidence-high">Confidence: high to low</option><option value="confidence-low">Confidence: low to high</option>
      <option value="latency-high">Latency: high to low</option><option value="latency-low">Latency: low to high</option>
    </select>
  </div>
  <div className="table-wrapper"><table>
    <thead><tr><th>Ticket ID</th><th>Category</th><th>Confidence</th><th>Status</th><th>Latency</th></tr></thead>
    <tbody>
      {filteredTickets.map(t => <tr key={t.ticket_id} className="p2-clickable" onClick={() => setSelectedTicket(t)} title="Click to view details">
        <td>{t.ticket_id.slice(0,8)}...</td><td>{t.predicted_category}</td><td><ConfidenceBar value={t.confidence} /></td>
        <td>{STATUS_LABELS[t.status] || t.status}</td><td>{t.latency_ms} ms</td>
      </tr>)}
      {!filteredTickets.length && <tr><td colSpan="5">{tickets.length ? "No tickets match these filters." : "No tickets classified yet."}</td></tr>}
    </tbody>
  </table></div>
  <p className="muted">Showing {filteredTickets.length} of {tickets.length} tickets. Click a row for details.</p>
</section>

<section className="panel">
  <h2>Dashboard Analytics</h2><p className="muted">Distribution of tickets currently stored in the application.</p>
  <div className="p2-analytics">
    <div className="p2-analytics-card"><h3>Predicted Category Distribution</h3>
      {categoryCounts.map(item => <div className="p2-bar-row" key={item.category}>
        <span>{item.category}</span><div className="p2-bar-bg"><div className="p2-bar" style={{width:`${item.count/maxCategoryCount*100}%`}} /></div><strong>{item.count}</strong>
      </div>)}
    </div>
    <div className="p2-analytics-card"><h3>Ticket Status Overview</h3>
      <div className="p2-status-track">{statusCounts.map(item => <span key={item.label} title={`${item.label}: ${item.count}`} style={{width:`${total ? item.count/total*100 : 0}%`,background:item.color}} />)}</div>
      {statusCounts.map(item => <div className="p2-status-row" key={item.label}><span>{item.label}</span><strong>{item.count}</strong></div>)}
    </div>
  </div>
</section>

<section className="panel">
  <div className="result-heading">
    <div>
      <h2>Human Review Queue</h2>
      <p className="muted">
        Review and correct low-confidence predictions
      </p>
    </div>

    <span className="review">
      {reviewTickets.length} Pending
    </span>
  </div>

  {reviewMessage && (
    <p className="muted">{reviewMessage}</p>
  )}

  {reviewTickets.length === 0 ? (
    <p className="muted">
      No tickets awaiting review.
    </p>
  ) : (
    <div className="review-list">
      {reviewTickets.map((t) => (
        <div className="review-card" key={t.ticket_id}>
          <div className="result-heading">
            <strong>Ticket #{t.ticket_id.slice(0, 8)}</strong>
            <span className="review">Pending</span>
          </div>

          <p className="review-description">
            {t.ticket_text}
          </p>

          <div className="review-details">
            <span>
              Predicted: <strong>{t.predicted_category}</strong>
            </span>
            <span>
              Confidence: <strong>{t.confidence}%</strong>
            </span>
          </div>

          <label className="review-label">
            Correct category
          </label>

          <select
            value={reviewCategories[t.ticket_id] || ""}
            onChange={(e) =>
              setReviewCategories((previous) => ({
                ...previous,
                [t.ticket_id]: e.target.value,
              }))
            }
          >
            <option value="">Select category</option>

            {categories.map((category) => (
              <option key={category} value={category}>
                {category}
              </option>
            ))}
          </select>

          <button
            onClick={() => resolveTicket(t.ticket_id)}
            disabled={reviewingId === t.ticket_id}
          >
            {reviewingId === t.ticket_id
              ? "Resolving..."
              : "Confirm & Resolve"}
          </button>
        </div>
      ))}
    </div>
  )}
</section>
<section className="panel">
  <div className="panel-header">
    <h2>Resolved Ticket History</h2>
    <span>{resolvedTickets.length} Resolved</span>
  </div>

  {resolvedTickets.length === 0 ? (
    <p>No resolved tickets yet.</p>
  ) : (
    <div className="table-container">
      <table>
        <thead>
          <tr>
            <th>Ticket ID</th>
            <th>Original Prediction</th>
            <th>Corrected Category</th>
            <th>Reviewer</th>
            <th>Reviewed At</th>
          </tr>
        </thead>

        <tbody>
          {resolvedTickets.map((ticket) => (
            <tr key={ticket.ticket_id}>
              <td>{ticket.ticket_id.slice(0, 8)}</td>
              <td>{ticket.predicted_category}</td>
              <td>{ticket.corrected_category || "—"}</td>
              <td>{ticket.reviewer || "—"}</td>
              <td>{ticket.reviewed_at || "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )}
</section>
        <TicketDetails ticket={selectedTicket} onClose={() => setSelectedTicket(null)} />
      </main>
    </div>
  );
}

function Stat({ title, value }) {
  return (
    <div className="stat-card">
      <p>{title}</p>
      <h2>{value}</h2>
    </div>
  );
}

export default App;
