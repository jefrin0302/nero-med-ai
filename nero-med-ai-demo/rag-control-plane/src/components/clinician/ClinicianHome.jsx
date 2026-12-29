import React, { useState } from 'react';
import { 
  Users, 
  Calendar, 
  AlertTriangle, 
  FileText, 
  PlusCircle, 
  Stethoscope, 
  CheckCircle, 
  Clock, 
  ArrowRight,
  FlaskConical,
  Activity,
  ChevronRight
} from 'lucide-react';

const INITIAL_APPOINTMENTS = [
  { id: 'apt-1', time: '09:00 AM', patientName: 'Arthur Pendelton', age: 34, sex: 'M', reason: 'Hepatosplenomegaly & Jaundice Follow-up', status: 'Completed', mrn: 'MRN-7801' },
  { id: 'apt-2', time: '10:30 AM', patientName: 'Maria Santos', age: 22, sex: 'F', reason: 'Tremor & Abnormal Ceruloplasmin Eval', status: 'In Progress', mrn: 'MRN-8422' },
  { id: 'apt-3', time: '11:15 AM', patientName: 'David Kim', age: 41, sex: 'M', reason: 'Wilson Disease Treatment Monitoring (D-Penicillamine)', status: 'Waiting', mrn: 'MRN-9103' },
  { id: 'apt-4', time: '01:45 PM', patientName: 'Sophia Williams', age: 19, sex: 'F', reason: 'Suspected Neuro-Wilson Presentation', status: 'Scheduled', mrn: 'MRN-6549' },
  { id: 'apt-5', time: '03:00 PM', patientName: 'James Chen', age: 52, sex: 'M', reason: 'Annual Copper Chelation Liver Biopsy Review', status: 'Scheduled', mrn: 'MRN-7231' },
];

const INITIAL_CRITICAL_ALERTS = [
  { 
    id: 'alt-1', 
    patientName: 'Maria Santos', 
    mrn: 'MRN-8422',
    test: 'Serum Ceruloplasmin', 
    value: '7.8 mg/dL', 
    normalRange: '20.0 - 40.0 mg/dL',
    severity: 'CRITICAL LOW',
    time: '25m ago',
    acknowledged: false
  },
  { 
    id: 'alt-2', 
    patientName: 'David Kim', 
    mrn: 'MRN-9103',
    test: '24-Hour Urinary Copper', 
    value: '198.4 µg/24h', 
    normalRange: '< 40.0 µg/24h',
    severity: 'CRITICAL HIGH',
    time: '1h ago',
    acknowledged: false
  },
  { 
    id: 'alt-3', 
    patientName: 'Lucas Grey', 
    mrn: 'MRN-5510',
    test: 'ALT / AST Transaminases', 
    value: '312 / 248 U/L', 
    normalRange: '< 35 U/L',
    severity: 'ABNORMAL HIGH',
    time: '2h ago',
    acknowledged: true
  }
];

export default function ClinicianHome() {
  const [appointments, setAppointments] = useState(INITIAL_APPOINTMENTS);
  const [criticalAlerts, setCriticalAlerts] = useState(INITIAL_CRITICAL_ALERTS);
  const [activeConsult, setActiveConsult] = useState(null);
  const [showOrderModal, setShowOrderModal] = useState(false);
  const [showNoteModal, setShowNoteModal] = useState(false);
  const [orderForm, setOrderForm] = useState({ patient: 'Maria Santos', panel: 'Wilson Disease Comprehensive (Ceruloplasmin + 24h Urine Cu)', priority: 'STAT' });
  const [noteForm, setNoteForm] = useState({ patient: 'Maria Santos', note: '' });

  const handleStartConsult = (apt) => {
    setAppointments(prev => prev.map(a => {
      if (a.id === apt.id) return { ...a, status: 'In Progress' };
      return a;
    }));
    setActiveConsult(apt);
  };

  const handleAcknowledgeAlert = (id) => {
    setCriticalAlerts(prev => prev.map(alt => {
      if (alt.id === id) return { ...alt, acknowledged: true };
      return alt;
    }));
  };

  const submitOrder = (e) => {
    e.preventDefault();
    alert(`[SUCCESS] Lab Order submitted: ${orderForm.panel} (Priority: ${orderForm.priority}) for ${orderForm.patient}`);
    setShowOrderModal(false);
  };

  const submitNote = (e) => {
    e.preventDefault();
    alert(`[SUCCESS] Clinical consultation note saved and signed to EHR for ${noteForm.patient}`);
    setShowNoteModal(false);
    setNoteForm({ patient: 'Maria Santos', note: '' });
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      
      {/* PAGE HEADER & QUICK ACTIONS */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-black text-slate-900 tracking-tight flex items-center gap-2">
            <Stethoscope className="w-6 h-6 text-blue-600" /> Clinician Workstation
          </h1>
          <p className="text-sm text-slate-500">
            Outpatient appointments, diagnostic consultation intake, and abnormal laboratory surveillance.
          </p>
        </div>
        
        {/* QUICK ACTION BUTTONS */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            id="clinician-new-note-btn"
            onClick={() => setShowNoteModal(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-white hover:bg-slate-50 text-slate-700 text-xs font-bold rounded-lg border border-slate-200 shadow-2xs transition-all"
          >
            <FileText className="w-4 h-4 text-blue-600" />
            New Clinical Note
          </button>
          <button
            type="button"
            id="clinician-order-lab-btn"
            onClick={() => setShowOrderModal(true)}
            className="inline-flex items-center gap-1.5 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold rounded-lg shadow-sm shadow-blue-200 transition-all"
          >
            <FlaskConical className="w-4 h-4" />
            Order Lab Test
          </button>
        </div>
      </div>

      {/* ACTIVE CONSULT HIGHLIGHT BANNER (If selected) */}
      {activeConsult && (
        <div className="p-4 bg-gradient-to-r from-blue-50 to-indigo-50 border border-blue-200 rounded-xl flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full bg-blue-600 text-white flex items-center justify-center font-bold text-xs">
              RX
            </div>
            <div>
              <div className="text-xs font-bold uppercase tracking-wider text-blue-700">Active Consult Session</div>
              <div className="text-sm font-bold text-slate-900">{activeConsult.patientName} ({activeConsult.age}y/{activeConsult.sex}) — {activeConsult.mrn}</div>
              <div className="text-xs text-slate-500">{activeConsult.reason}</div>
            </div>
          </div>
          <button
            onClick={() => setShowNoteModal(true)}
            className="px-3 py-1.5 bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold rounded-lg shadow-2xs"
          >
            Document Intake Note →
          </button>
        </div>
      )}

      {/* TODAY'S APPOINTMENT QUEUE & CRITICAL LAB ALERTS */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* APPOINTMENT QUEUE (2 COLS) */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 shadow-2xs overflow-hidden">
          <div className="p-4 sm:p-5 border-b border-slate-200 flex items-center justify-between">
            <div>
              <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
                <Calendar className="w-4 h-4 text-blue-600" /> Today's Patient Appointment Queue
              </h2>
              <p className="text-xs text-slate-500">Scheduled consultations awaiting attending review.</p>
            </div>
            <span className="text-xs font-bold text-blue-600 bg-blue-50 px-2.5 py-1 rounded-full border border-blue-100">
              {appointments.filter(a => a.status !== 'Completed').length} Pending Today
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs" id="clinician-appointment-queue">
              <thead className="bg-slate-50/80 text-slate-500 font-bold uppercase tracking-wider text-[10px] border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3">Time</th>
                  <th className="px-4 py-3">Patient &amp; MRN</th>
                  <th className="px-4 py-3">Visit Reason</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Consult Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {appointments.map((apt) => (
                  <tr key={apt.id} className="hover:bg-slate-50/60 transition-colors">
                    <td className="px-5 py-3.5 font-bold text-slate-800 whitespace-nowrap">
                      {apt.time}
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="font-bold text-slate-900">{apt.patientName}</div>
                      <div className="text-[11px] text-slate-400">{apt.mrn} • {apt.age}y/{apt.sex}</div>
                    </td>
                    <td className="px-4 py-3.5 text-slate-600 max-w-xs truncate">
                      {apt.reason}
                    </td>
                    <td className="px-4 py-3.5">
                      <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider ${
                        apt.status === 'Completed' ? 'bg-slate-100 text-slate-600' :
                        apt.status === 'In Progress' ? 'bg-amber-100 text-amber-800 animate-pulse' :
                        apt.status === 'Waiting' ? 'bg-blue-100 text-blue-800' :
                        'bg-slate-100 text-slate-500'
                      }`}>
                        {apt.status}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 text-right">
                      {apt.status === 'Completed' ? (
                        <span className="text-[11px] text-emerald-600 font-semibold inline-flex items-center gap-1">
                          <CheckCircle className="w-3.5 h-3.5" /> Reviewed
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => handleStartConsult(apt)}
                          className={`text-xs font-bold px-3 py-1 rounded-lg transition-all ${
                            apt.status === 'In Progress'
                              ? 'bg-amber-500 text-white hover:bg-amber-600'
                              : 'bg-blue-600 hover:bg-blue-700 text-white shadow-2xs'
                          }`}
                        >
                          {apt.status === 'In Progress' ? 'Resume Consult' : 'Start Consult'}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* CRITICAL/ABNORMAL LAB ALERTS WIDGET (1 COL) */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-2xs p-5 flex flex-col" id="clinician-lab-alerts">
          <div className="flex items-center justify-between pb-3 border-b border-slate-200 mb-4">
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-600" /> Abnormal Lab Alerts
            </h2>
            <span className="text-[10px] font-bold uppercase tracking-wider bg-rose-50 text-rose-700 px-2 py-0.5 rounded-full border border-rose-100">
              Needs Review
            </span>
          </div>

          <div className="space-y-3 flex-1 overflow-y-auto max-h-[380px] pr-1">
            {criticalAlerts.map((alt) => (
              <div 
                key={alt.id} 
                className={`p-3.5 rounded-xl border transition-all ${
                  alt.acknowledged 
                    ? 'bg-slate-50 border-slate-200 opacity-60' 
                    : 'bg-rose-50/50 border-rose-200 shadow-2xs'
                }`}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="font-bold text-xs text-slate-900">{alt.patientName}</span>
                  <span className={`text-[10px] font-extrabold uppercase px-1.5 py-0.5 rounded-md ${
                    alt.severity.includes('LOW') ? 'bg-amber-100 text-amber-800' : 'bg-rose-100 text-rose-800'
                  }`}>
                    {alt.severity}
                  </span>
                </div>

                <div className="text-xs font-semibold text-slate-800 mb-0.5">{alt.test}</div>
                <div className="flex items-baseline gap-2 mb-2">
                  <span className="text-base font-black text-rose-600">{alt.value}</span>
                  <span className="text-[11px] text-slate-400">(Ref: {alt.normalRange})</span>
                </div>

                <div className="flex items-center justify-between pt-2 border-t border-slate-200/60">
                  <span className="text-[10px] text-slate-400 font-medium">{alt.time} • {alt.mrn}</span>
                  {!alt.acknowledged ? (
                    <button
                      type="button"
                      onClick={() => handleAcknowledgeAlert(alt.id)}
                      className="text-[11px] font-bold text-blue-600 hover:text-blue-800 transition-colors"
                    >
                      Acknowledge Alert ✓
                    </button>
                  ) : (
                    <span className="text-[10px] text-emerald-600 font-semibold">Acknowledged</span>
                  )}
                </div>
              </div>
            ))}
          </div>

          <div className="pt-4 border-t border-slate-200 mt-4 text-center">
            <button
              type="button"
              onClick={() => alert('Opening Full Hospital Diagnostic Lab Ingestion Ledger')}
              className="text-xs font-bold text-blue-600 hover:text-blue-800 transition-colors"
            >
              View Full Lab Ledger →
            </button>
          </div>
        </div>

      </div>

      {/* ORDER LAB TEST MODAL */}
      {showOrderModal && (
        <div className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl border border-slate-200 animate-in fade-in zoom-in-95 duration-150">
            <h3 className="text-lg font-bold text-slate-900 mb-1">Requisition Laboratory Diagnostic Panel</h3>
            <p className="text-xs text-slate-500 mb-4">Direct dispatch to Central Biochemistry &amp; Pathology Queue.</p>

            <form onSubmit={submitOrder} className="space-y-3.5">
              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Patient</label>
                <select
                  value={orderForm.patient}
                  onChange={(e) => setOrderForm({ ...orderForm, patient: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none"
                >
                  {appointments.map(a => (
                    <option key={a.id} value={a.patientName}>{a.patientName} ({a.mrn})</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Diagnostic Test Panel</label>
                <select
                  value={orderForm.panel}
                  onChange={(e) => setOrderForm({ ...orderForm, panel: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none"
                >
                  <option value="Wilson Disease Comprehensive">Wilson Disease Comprehensive (Ceruloplasmin + 24h Urine Cu)</option>
                  <option value="Hepatic Functional Panel">Hepatic Functional Panel (ALT, AST, Bilirubin, Albumin, ALP)</option>
                  <option value="Serum Free Copper & Slit Lamp">Serum Free Copper &amp; Slit Lamp Corneal Screening</option>
                  <option value="ATP7B Genetic Sequencing">ATP7B Targeted Gene Exon Sequencing</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Priority Level</label>
                <div className="flex gap-4">
                  <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                    <input
                      type="radio"
                      name="priority"
                      value="STAT"
                      checked={orderForm.priority === 'STAT'}
                      onChange={() => setOrderForm({ ...orderForm, priority: 'STAT' })}
                    />
                    <span className="font-bold text-rose-600">STAT (Immediate &lt; 1hr)</span>
                  </label>
                  <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                    <input
                      type="radio"
                      name="priority"
                      value="Routine"
                      checked={orderForm.priority === 'Routine'}
                      onChange={() => setOrderForm({ ...orderForm, priority: 'Routine' })}
                    />
                    <span>Routine (Standard TAT)</span>
                  </label>
                </div>
              </div>

              <div className="flex items-center justify-end gap-2 pt-4 border-t border-slate-200 mt-4">
                <button
                  type="button"
                  onClick={() => setShowOrderModal(false)}
                  className="px-3.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 rounded-lg"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-1.5 text-xs font-bold bg-blue-600 hover:bg-blue-700 text-white rounded-lg shadow-sm"
                >
                  Dispatch Order
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* NEW NOTE MODAL */}
      {showNoteModal && (
        <div className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl max-w-lg w-full p-6 shadow-2xl border border-slate-200 animate-in fade-in zoom-in-95 duration-150">
            <h3 className="text-lg font-bold text-slate-900 mb-1">Document Clinical Progress Note</h3>
            <p className="text-xs text-slate-500 mb-4">Signs directly to the patient's electronic health record.</p>

            <form onSubmit={submitNote} className="space-y-3.5">
              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Patient</label>
                <select
                  value={noteForm.patient}
                  onChange={(e) => setNoteForm({ ...noteForm, patient: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none"
                >
                  {appointments.map(a => (
                    <option key={a.id} value={a.patientName}>{a.patientName} ({a.mrn})</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">SOAP Clinical Assessment</label>
                <textarea
                  required
                  rows={4}
                  placeholder="Subjective: Patient presents with persistent bilateral resting tremor...&#10;Objective: Ceruloplasmin 7.8 mg/dL, KF rings visible...&#10;Assessment: High Leipzig Wilson Score (6 points).&#10;Plan: Initiate Zinc acetate chelation therapy..."
                  value={noteForm.note}
                  onChange={(e) => setNoteForm({ ...noteForm, note: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none focus:ring-1 focus:ring-blue-500"
                />
              </div>

              <div className="flex items-center justify-end gap-2 pt-4 border-t border-slate-200 mt-4">
                <button
                  type="button"
                  onClick={() => setShowNoteModal(false)}
                  className="px-3.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 rounded-lg"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-1.5 text-xs font-bold bg-blue-600 hover:bg-blue-700 text-white rounded-lg shadow-sm"
                >
                  Sign &amp; File to EHR
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

    </div>
  );
}
