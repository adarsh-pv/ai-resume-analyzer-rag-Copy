import { Award, Briefcase, Cpu, Lightbulb } from "lucide-react";
import type { DashboardKPIs } from "../types/api";

interface KpiGridProps {
  kpis: DashboardKPIs;
}

export function KpiGrid({ kpis }: KpiGridProps) {
  const experienceText =
    kpis.experience_years === null ? "N/A" : `${kpis.experience_years} yrs`;

  return (
    <div className="kpi-section">
      <div className="kpi-grid">
        <div className="kpi-card kpi-highlight">
          <div className="kpi-label">
            <Award size={18} />
            <span>Resume score</span>
          </div>
          <div className="kpi-value">{kpis.resume_score}/100</div>
          <div className="kpi-sub">Overall quality indicator</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Cpu size={18} />
            <span>Skills detected</span>
          </div>
          <div className="kpi-value">{kpis.skills_detected}</div>
          <div className="kpi-sub">Technical skills extracted</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Briefcase size={18} />
            <span>Experience</span>
          </div>
          <div className="kpi-value">{experienceText}</div>
          <div className="kpi-sub">Experience stated in resume</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Lightbulb size={18} />
            <span>Improvement areas</span>
          </div>
          <div className="kpi-value">{kpis.improvement_areas}</div>
          <div className="kpi-sub">Potential gaps identified</div>
        </div>
      </div>

      <p className="disclaimer-note">{kpis.score_disclaimer}</p>
    </div>
  );
}
