import React, { useState } from 'react';
import { 
  Cpu, 
  Wrench, 
  Calendar, 
  CheckCircle2, 
  AlertTriangle, 
  Clock, 
  Activity, 
  Settings, 
  Plus, 
  RotateCw,
  Sliders,
  Check
} from 'lucide-react';

const INITIAL_EQUIPMENT = [
  { id: 'EQ-01', name: 'Siemens Magnetom Vida 3T MRI', location: 'Imaging Suite B1', status: 'Online', lastCalibrated: 'Today, 06:30 AM', healthScore: 98, uptime: '99.4%' },
  { id: 'EQ-02', name: 'GE Revolution Apex 512-Slice CT', location: 'Radiology Bay 2', status: 'Calibrating', lastCalibrated: 'In Progress (Cycle 3/4)', healthScore: 89, uptime: '97.2%' },
  { id: 'EQ-03', name: 'Beckman Coulter DxH 900 Analyzer', location: 'Biochemistry Core', status: 'Maintenance Due', lastCalibrated: '14 days ago', healthScore: 74, uptime: '94.8%' },
  { id: 'EQ-04', name: 'Agilent 7850 ICP-MS (Trace Copper)', location: 'Metals & Toxicology Lab', status: 'Online', lastCalibrated: 'Yesterday, 18:00', healthScore: 99, uptime: '99.9%' },
];

const INITIAL_SCAN_QUEUE = [
  { id: 'SCN-101', patientName: 'Arthur Pendelton', mrn: 'MRN-7801', procedure: 'Brain MRI T2 / FLAIR (Basal Ganglia Panda Sign)', time: '10:30 AM', scanner: 'Siemens 3T MRI', status: 'In Scan' },
  { id: 'SCN-102', patientName: 'Maria Santos', mrn: 'MRN-8422', procedure: 'High-Resolution Abdominal Doppler Ultrasound', time: '11:15 AM', scanner: 'Philips EPIQ 7', status: 'Ready' },
  { id: 'SCN-103', patientName: 'David Kim', mrn: 'MRN-9103', procedure: 'Slit Lamp Anterior Segment Slit-Lamp Photography', time: '01:00 PM', scanner: 'Zeiss SL 800', status: 'Scheduled' },
  { id: 'SCN-104', patientName: 'Lucas Grey', mrn: 'MRN-5510', procedure: 'Dual-Energy Abdominal CT for Copper Parenchymal Density', time: '02:30 PM', scanner: 'GE Revolution CT', status: 'Scheduled' },
];

const INITIAL_MAINTENANCE_TICKETS = [
  { id: 'TKT-441', equipment: 'Beckman Coulter DxH 900', issue: 'Optical flow cell sheath fluid pressure delta exceeds ±5%', priority: 'HIGH', status: 'Open', reportedBy: 'Elena Rostova' },
  { id: 'TKT-442', equipment: 'GE Revolution Apex CT', issue: 'Routine 500-hour tube focal spot re-alignment and beam calibration', priority: 'MEDIUM', status: 'In Progress', reportedBy: 'Alex Rivera' },
  { id: 'TKT-443', equipment: 'Centrifuge 4 (Cold Room)', issue: 'Imbalance sensor tripping at 4,000 RPM', priority: 'LOW', status: 'Open', reportedBy: 'Liam O’Connor' },
];

export default function TechnicianHome() {
  const [equipmentList, setEquipmentList] = useState(INITIAL_EQUIPMENT);
  const [scanQueue, setScanQueue] = useState(INITIAL_SCAN_QUEUE);
  const [tickets, setTickets] = useState(INITIAL_MAINTENANCE_TICKETS);
  const [showLogModal, setShowLogModal] = useState(false);
  const [ticketForm, setTicketForm] = useState({ equipment: 'Siemens Magnetom Vida 3T MRI', issue: '', priority: 'MEDIUM' });

  const handleUpdateScanStatus = (scanId, newStatus) => {
    setScanQueue(prev => prev.map(s => {
      if (s.id === scanId) return { ...s, status: newStatus };
      return s;
    }));
  };

  const handleCreateTicket = (e) => {
    e.preventDefault();
    if (!ticketForm.issue) return;
    const newTkt = {
      id: `TKT-${Math.floor(450 + Math.random() * 50)}`,
      equipment: ticketForm.equipment,
      issue: ticketForm.issue,
      priority: ticketForm.priority,
      status: 'Open',
      reportedBy: 'Alex Rivera'
    };
    setTickets([newTkt, ...tickets]);
    alert(`[SUCCESS] Maintenance Work Order #${newTkt.id} created for ${ticketForm.equipment}.`);
    setShowLogModal(false);
    setTicketForm({ equipment: 'Siemens Magnetom Vida 3T MRI', issue: '', priority: 'MEDIUM' });
  };

  const handleResolveTicket = (ticketId) => {
    setTickets(prev => prev.map(t => {
      if (t.id === ticketId) return { ...t, status: 'Resolved' };
      return t;
    }));
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      
      {/* PAGE HEADER */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-black text-slate-900 tracking-tight flex items-center gap-2">
            <Cpu className="w-6 h-6 text-cyan-600" /> Biomedical &amp; Imaging Engineering Console
          </h1>
          <p className="text-sm text-slate-500">
            Hardware lifecycle observability, diagnostic scan scheduling, and technical calibration logs.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            id="technician-log-maintenance-btn"
            onClick={() => setShowLogModal(true)}
            className="inline-flex items-center gap-1.5 px-4 py-2 bg-cyan-600 hover:bg-cyan-700 text-white text-xs font-bold rounded-lg shadow-sm shadow-cyan-200 transition-all"
          >
            <Wrench className="w-4 h-4" />
            Log Maintenance Ticket
          </button>
        </div>
      </div>

      {/* MEDICAL EQUIPMENT & IMAGING STATUS GRID */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-600" /> Medical Equipment &amp; Imaging Status Grid
          </h2>
          <span className="text-xs text-slate-500 font-medium">Auto-ping interval: 15s</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4" id="technician-equipment-grid">
          {equipmentList.map((eq) => (
            <div key={eq.id} className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs relative flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">{eq.id}</span>
                  <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-extrabold uppercase tracking-wider ${
                    eq.status === 'Online' ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' :
                    eq.status === 'Calibrating' ? 'bg-amber-50 text-amber-700 border border-amber-200' :
                    'bg-rose-50 text-rose-700 border border-rose-200 animate-pulse'
                  }`}>
                    <span className={`w-1.5 h-1.5 rounded-full ${
                      eq.status === 'Online' ? 'bg-emerald-500' :
                      eq.status === 'Calibrating' ? 'bg-amber-500' : 'bg-rose-500'
                    }`} />
                    {eq.status}
                  </span>
                </div>

                <h3 className="font-bold text-slate-900 text-sm leading-snug">{eq.name}</h3>
                <p className="text-xs text-slate-500 mt-0.5">{eq.location}</p>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-100 space-y-1.5 text-xs">
                <div className="flex justify-between text-slate-500">
                  <span>Calibration:</span>
                  <span className="font-semibold text-slate-700">{eq.lastCalibrated}</span>
                </div>
                <div className="flex justify-between text-slate-500">
                  <span>Uptime:</span>
                  <span className="font-bold text-emerald-600">{eq.uptime}</span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* PROCEDURES / SCAN QUEUE & OPEN MAINTENANCE TICKETS */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* ASSIGNED SCAN QUEUE (2 COLS) */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 shadow-2xs overflow-hidden">
          <div className="p-4 sm:p-5 border-b border-slate-200 flex items-center justify-between">
            <div>
              <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
                <Calendar className="w-4 h-4 text-cyan-600" /> Assigned Technical Procedures &amp; Scan Queue
              </h2>
              <p className="text-xs text-slate-500">Imaging protocols and scanner operator room allocations.</p>
            </div>
            <span className="text-xs font-bold text-cyan-700 bg-cyan-50 px-2.5 py-1 rounded-full border border-cyan-100">
              {scanQueue.length} Active Procedures
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs" id="technician-scan-queue">
              <thead className="bg-slate-50/80 text-slate-500 font-bold uppercase tracking-wider text-[10px] border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3">Time</th>
                  <th className="px-4 py-3">Patient &amp; MRN</th>
                  <th className="px-4 py-3">Procedure &amp; Device</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Procedure Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {scanQueue.map((scan) => (
                  <tr key={scan.id} className="hover:bg-slate-50/60 transition-colors">
                    <td className="px-5 py-3.5 font-bold text-slate-800 whitespace-nowrap">
                      {scan.time}
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="font-bold text-slate-900">{scan.patientName}</div>
                      <div className="text-[11px] text-slate-400">{scan.mrn}</div>
                    </td>
                    <td className="px-4 py-3.5 max-w-sm">
                      <div className="font-semibold text-slate-800">{scan.procedure}</div>
                      <div className="text-[11px] text-cyan-700 font-medium">{scan.scanner}</div>
                    </td>
                    <td className="px-4 py-3.5">
                      <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider ${
                        scan.status === 'In Scan' ? 'bg-amber-100 text-amber-800 animate-pulse' :
                        scan.status === 'Ready' ? 'bg-cyan-100 text-cyan-800' :
                        scan.status === 'Completed' ? 'bg-emerald-100 text-emerald-800' :
                        'bg-slate-100 text-slate-600'
                      }`}>
                        {scan.status}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 text-right whitespace-nowrap">
                      {scan.status === 'Completed' ? (
                        <span className="text-[11px] text-emerald-600 font-semibold inline-flex items-center gap-1">
                          <Check className="w-3.5 h-3.5" /> Transferred to PACS
                        </span>
                      ) : (
                        <div className="flex items-center justify-end gap-1.5">
                          {scan.status === 'Ready' && (
                            <button
                              type="button"
                              onClick={() => handleUpdateScanStatus(scan.id, 'In Scan')}
                              className="px-2.5 py-1 text-xs font-bold bg-cyan-600 hover:bg-cyan-700 text-white rounded-md shadow-2xs"
                            >
                              Start Scan
                            </button>
                          )}
                          {scan.status === 'In Scan' && (
                            <button
                              type="button"
                              onClick={() => handleUpdateScanStatus(scan.id, 'Completed')}
                              className="px-2.5 py-1 text-xs font-bold bg-emerald-600 hover:bg-emerald-700 text-white rounded-md shadow-2xs"
                            >
                              Finish &amp; DICOM Push
                            </button>
                          )}
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* OPEN MAINTENANCE & CALIBRATION TICKETS (1 COL) */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-2xs p-5 flex flex-col" id="technician-maintenance-tickets">
          <div className="flex items-center justify-between pb-3 border-b border-slate-200 mb-4">
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <Wrench className="w-4 h-4 text-cyan-600" /> Maintenance Tickets
            </h2>
            <span className="text-[10px] font-bold uppercase tracking-wider bg-amber-50 text-amber-700 px-2 py-0.5 rounded-full border border-amber-100">
              {tickets.filter(t => t.status !== 'Resolved').length} Active
            </span>
          </div>

          <div className="space-y-3 flex-1 overflow-y-auto max-h-[380px] pr-1">
            {tickets.map((tkt) => (
              <div 
                key={tkt.id}
                className={`p-3.5 rounded-xl border transition-all ${
                  tkt.status === 'Resolved' 
                    ? 'bg-slate-50 border-slate-200 opacity-60' 
                    : 'bg-slate-50/70 border-slate-200 hover:border-cyan-200'
                }`}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="font-bold text-xs text-slate-900">{tkt.equipment}</span>
                  <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded-md ${
                    tkt.priority === 'HIGH' ? 'bg-rose-100 text-rose-800' :
                    tkt.priority === 'MEDIUM' ? 'bg-amber-100 text-amber-800' :
                    'bg-slate-100 text-slate-700'
                  }`}>
                    {tkt.priority}
                  </span>
                </div>

                <p className="text-xs text-slate-600 mb-2 leading-relaxed">
                  {tkt.issue}
                </p>

                <div className="flex items-center justify-between pt-2 border-t border-slate-200/60">
                  <span className="text-[10px] text-slate-400 font-mono">{tkt.id} • By {tkt.reportedBy}</span>
                  {tkt.status !== 'Resolved' ? (
                    <button
                      type="button"
                      onClick={() => handleResolveTicket(tkt.id)}
                      className="text-[11px] font-bold text-cyan-700 hover:text-cyan-900 transition-colors"
                    >
                      Complete Ticket ✓
                    </button>
                  ) : (
                    <span className="text-[10px] text-emerald-600 font-semibold">Resolved</span>
                  )}
                </div>
              </div>
            ))}
          </div>

          <div className="pt-4 border-t border-slate-200 mt-4 text-center">
            <button
              type="button"
              onClick={() => alert('Generating Biomedical Engineering Compliance & Calibration Report.')}
              className="text-xs font-bold text-cyan-700 hover:text-cyan-900 transition-colors"
            >
              Export Calibration Report →
            </button>
          </div>
        </div>

      </div>

      {/* LOG MAINTENANCE MODAL */}
      {showLogModal && (
        <div className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl border border-slate-200 animate-in fade-in zoom-in-95 duration-150">
            <h3 className="text-lg font-bold text-slate-900 mb-1">Create Maintenance Work Order</h3>
            <p className="text-xs text-slate-500 mb-4">Log technical issue or scheduled calibration requirement.</p>

            <form onSubmit={handleCreateTicket} className="space-y-3.5">
              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Medical Device</label>
                <select
                  value={ticketForm.equipment}
                  onChange={(e) => setTicketForm({ ...ticketForm, equipment: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none"
                >
                  {equipmentList.map(eq => (
                    <option key={eq.id} value={eq.name}>{eq.name} ({eq.location})</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Issue Description / Task</label>
                <textarea
                  required
                  rows={3}
                  placeholder="e.g. RF coil signal-to-noise ratio check failed on Channel 4..."
                  value={ticketForm.issue}
                  onChange={(e) => setTicketForm({ ...ticketForm, issue: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none focus:ring-1 focus:ring-cyan-500"
                />
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Priority</label>
                <select
                  value={ticketForm.priority}
                  onChange={(e) => setTicketForm({ ...ticketForm, priority: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none"
                >
                  <option value="LOW">Low (Scheduled / Preventative)</option>
                  <option value="MEDIUM">Medium (Degraded Performance)</option>
                  <option value="HIGH">High (Equipment Inoperable / Out of Service)</option>
                </select>
              </div>

              <div className="flex items-center justify-end gap-2 pt-4 border-t border-slate-200 mt-4">
                <button
                  type="button"
                  onClick={() => setShowLogModal(false)}
                  className="px-3.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 rounded-lg"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-1.5 text-xs font-bold bg-cyan-600 hover:bg-cyan-700 text-white rounded-lg shadow-sm"
                >
                  Submit Ticket
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

    </div>
  );
}
