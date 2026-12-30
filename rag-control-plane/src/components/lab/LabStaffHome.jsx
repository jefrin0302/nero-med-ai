import React, { useState } from 'react';
import { 
  FlaskConical, 
  Microscope, 
  Clock, 
  AlertOctagon, 
  CheckCircle2, 
  Filter, 
  Search, 
  ArrowUpRight, 
  FileSpreadsheet,
  Check,
  Flag
} from 'lucide-react';

const INITIAL_TEST_QUEUE = [
  { 
    orderId: 'LAB-8041', 
    patientName: 'Maria Santos', 
    mrn: 'MRN-8422', 
    panel: 'Wilson Disease Diagnostic Panel (Ceruloplasmin + 24h Urine Cu)', 
    priority: 'STAT', 
    sampleStatus: 'Analyzing', 
    timeOrdered: '09:40 AM',
    orderedBy: 'Dr. Marcus Vance'
  },
  { 
    orderId: 'LAB-8042', 
    patientName: 'David Kim', 
    mrn: 'MRN-9103', 
    panel: 'Hepatic Enzyme Panel (ALT, AST, Bilirubin, Albumin, ALP)', 
    priority: 'STAT', 
    sampleStatus: 'Sample Collected', 
    timeOrdered: '10:05 AM',
    orderedBy: 'Dr. Marcus Vance'
  },
  { 
    orderId: 'LAB-8043', 
    patientName: 'Arthur Pendelton', 
    mrn: 'MRN-7801', 
    panel: 'Serum Free Copper & Complete Blood Count', 
    priority: 'Routine', 
    sampleStatus: 'Certified', 
    timeOrdered: '08:15 AM',
    orderedBy: 'Dr. Sarah Lin'
  },
  { 
    orderId: 'LAB-8044', 
    patientName: 'Sophia Williams', 
    mrn: 'MRN-6549', 
    panel: 'ATP7B Gene Exon Direct Sanger Sequencing', 
    priority: 'Routine', 
    sampleStatus: 'Pending Collection', 
    timeOrdered: '10:30 AM',
    orderedBy: 'Dr. Chloe Bennett'
  },
  { 
    orderId: 'LAB-8045', 
    patientName: 'Lucas Grey', 
    mrn: 'MRN-5510', 
    panel: '24-Hour Urinary Copper Excretion Assay', 
    priority: 'STAT', 
    sampleStatus: 'Sample Collected', 
    timeOrdered: '10:45 AM',
    orderedBy: 'Dr. Marcus Vance'
  }
];

export default function LabStaffHome() {
  const [testQueue, setTestQueue] = useState(INITIAL_TEST_QUEUE);
  const [priorityFilter, setPriorityFilter] = useState('ALL');
  const [searchTerm, setSearchTerm] = useState('');
  const [resultModalTest, setResultModalTest] = useState(null);
  const [resultInputs, setResultInputs] = useState({ ceruloplasmin: '12.4', copper: '142', alt: '115' });

  const handleMarkCollected = (orderId) => {
    setTestQueue(prev => prev.map(t => {
      if (t.orderId === orderId) {
        return { ...t, sampleStatus: 'Sample Collected' };
      }
      return t;
    }));
  };

  const handleFlagCritical = (orderId) => {
    setTestQueue(prev => prev.map(t => {
      if (t.orderId === orderId) {
        alert(`[CRITICAL FLAG BROADCAST] Order #${orderId} (${t.patientName}) marked as CRITICAL PANIC VALUE. Attending physician Dr. Marcus Vance notified.`);
        return { ...t, priority: 'STAT', flagged: true };
      }
      return t;
    }));
  };

  const handleOpenResults = (test) => {
    setResultModalTest(test);
  };

  const handleSaveResults = (e) => {
    e.preventDefault();
    if (!resultModalTest) return;
    setTestQueue(prev => prev.map(t => {
      if (t.orderId === resultModalTest.orderId) {
        return { ...t, sampleStatus: 'Certified' };
      }
      return t;
    }));
    alert(`[CERTIFIED] Laboratory findings verified and certified into Hospital LIS for #${resultModalTest.orderId}`);
    setResultModalTest(null);
  };

  const filteredTests = testQueue.filter(t => {
    const matchesSearch = t.patientName.toLowerCase().includes(searchTerm.toLowerCase()) || 
                          t.orderId.toLowerCase().includes(searchTerm.toLowerCase()) ||
                          t.panel.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesPriority = priorityFilter === 'ALL' || t.priority === priorityFilter;
    return matchesSearch && matchesPriority;
  });

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      
      {/* PAGE HEADER */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-black text-slate-900 tracking-tight flex items-center gap-2">
            <FlaskConical className="w-6 h-6 text-emerald-600" /> Laboratory Diagnostic Bench
          </h1>
          <p className="text-sm text-slate-500">
            Pathology specimen processing, STAT panel turnaround tracking, and critical result verification.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => alert('Batch Specimen Barcode Ingestion tool ready for automated tube rack scan.')}
            className="inline-flex items-center gap-1.5 px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-bold rounded-lg shadow-sm shadow-emerald-200 transition-all"
          >
            <Microscope className="w-4 h-4" />
            Scan Specimen Batch
          </button>
        </div>
      </div>

      {/* TAT & PENDING COUNTERS */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        
        {/* STAT Turnaround Time */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Average STAT TAT</span>
            <div className="w-8 h-8 rounded-lg bg-rose-50 text-rose-600 flex items-center justify-center font-bold text-xs">
              STAT
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="lab-kpi-stat-tat">
            38.4 <span className="text-base font-semibold text-slate-500">min</span>
          </div>
          <p className="mt-1 text-xs text-emerald-600 font-semibold flex items-center gap-1">
            <CheckCircle2 className="w-3.5 h-3.5" /> Target &lt; 60 min achieved
          </p>
        </div>

        {/* Routine Turnaround Time */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Routine TAT</span>
            <div className="w-8 h-8 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
              <Clock className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="lab-kpi-routine-tat">
            3.2 <span className="text-base font-semibold text-slate-500">hrs</span>
          </div>
          <p className="mt-1 text-xs text-slate-500">Standard outpatient panels</p>
        </div>

        {/* Pending Verification */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Pending Verification</span>
            <div className="w-8 h-8 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center font-bold text-xs">
              WAIT
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="lab-kpi-pending-count">
            {testQueue.filter(t => t.sampleStatus !== 'Certified').length}
          </div>
          <p className="mt-1 text-xs text-amber-600 font-medium">Awaiting certified signoff</p>
        </div>

        {/* Critical Flags Issued */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Critical Flags Today</span>
            <div className="w-8 h-8 rounded-lg bg-rose-50 text-rose-600 flex items-center justify-center">
              <AlertOctagon className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-rose-600" id="lab-kpi-critical-flags">
            3
          </div>
          <p className="mt-1 text-xs text-slate-500">Panic values broadcasted to EHR</p>
        </div>

      </div>

      {/* PRIORITIZED DIAGNOSTIC TEST QUEUE */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-2xs overflow-hidden">
        
        <div className="p-4 sm:p-5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-emerald-600" /> Prioritized Diagnostic Test Queue
            </h2>
            <p className="text-xs text-slate-500">Real-time specimen collection, analyzer execution, and results verification.</p>
          </div>

          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                placeholder="Search order or patient..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="pl-8 pr-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:ring-1 focus:ring-emerald-500 w-48"
              >
              </input>
            </div>

            <select
              value={priorityFilter}
              onChange={(e) => setPriorityFilter(e.target.value)}
              className="px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-700 font-medium focus:outline-none focus:ring-1 focus:ring-emerald-500"
            >
              <option value="ALL">All Priorities</option>
              <option value="STAT">STAT Orders Only</option>
              <option value="Routine">Routine Orders Only</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs" id="lab-test-queue">
            <thead className="bg-slate-50/80 text-slate-500 font-bold uppercase tracking-wider text-[10px] border-b border-slate-200">
              <tr>
                <th className="px-5 py-3">Order &amp; Priority</th>
                <th className="px-4 py-3">Patient &amp; MRN</th>
                <th className="px-4 py-3">Test Panel Requisition</th>
                <th className="px-4 py-3">Sample Status</th>
                <th className="px-4 py-3 text-right">Bench Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredTests.map((test) => (
                <tr key={test.orderId} className="hover:bg-slate-50/60 transition-colors">
                  
                  {/* Order & Priority */}
                  <td className="px-5 py-3.5 whitespace-nowrap">
                    <div className="font-bold font-mono text-slate-900">{test.orderId}</div>
                    <div className="mt-0.5">
                      <span className={`inline-flex items-center px-1.5 py-0.5 rounded-sm text-[10px] font-extrabold tracking-wider ${
                        test.priority === 'STAT' ? 'bg-rose-100 text-rose-800 animate-pulse' : 'bg-slate-100 text-slate-600'
                      }`}>
                        {test.priority}
                      </span>
                      <span className="text-[10px] text-slate-400 ml-1.5 font-mono">{test.timeOrdered}</span>
                    </div>
                  </td>

                  {/* Patient & MRN */}
                  <td className="px-4 py-3.5">
                    <div className="font-bold text-slate-900">{test.patientName}</div>
                    <div className="text-[11px] text-slate-400">{test.mrn} • Req: {test.orderedBy}</div>
                  </td>

                  {/* Test Panel */}
                  <td className="px-4 py-3.5 text-slate-700 font-medium max-w-sm">
                    {test.panel}
                  </td>

                  {/* Sample Status */}
                  <td className="px-4 py-3.5">
                    <span className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-bold ${
                      test.sampleStatus === 'Certified' ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' :
                      test.sampleStatus === 'Analyzing' ? 'bg-blue-50 text-blue-700 border border-blue-200' :
                      test.sampleStatus === 'Sample Collected' ? 'bg-amber-50 text-amber-700 border border-amber-200' :
                      'bg-slate-100 text-slate-600 border border-slate-200'
                    }`}>
                      <span className={`w-1.5 h-1.5 rounded-full ${
                        test.sampleStatus === 'Certified' ? 'bg-emerald-500' :
                        test.sampleStatus === 'Analyzing' ? 'bg-blue-500 animate-ping' :
                        test.sampleStatus === 'Sample Collected' ? 'bg-amber-500' : 'bg-slate-400'
                      }`} />
                      {test.sampleStatus}
                    </span>
                  </td>

                  {/* Interactive Status Actions */}
                  <td className="px-4 py-3.5 text-right whitespace-nowrap">
                    <div className="flex items-center justify-end gap-1.5">
                      
                      {/* Mark Collected Button */}
                      {test.sampleStatus === 'Pending Collection' && (
                        <button
                          type="button"
                          onClick={() => handleMarkCollected(test.orderId)}
                          className="px-2.5 py-1 text-xs font-bold bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 rounded-md transition-colors"
                        >
                          Mark Collected
                        </button>
                      )}

                      {/* Enter Results Button */}
                      {test.sampleStatus !== 'Certified' && (
                        <button
                          type="button"
                          onClick={() => handleOpenResults(test)}
                          className="px-2.5 py-1 text-xs font-bold bg-emerald-600 hover:bg-emerald-700 text-white rounded-md shadow-2xs transition-colors"
                        >
                          Enter Results
                        </button>
                      )}

                      {/* Flag Critical Button */}
                      <button
                        type="button"
                        onClick={() => handleFlagCritical(test.orderId)}
                        className="p-1 text-slate-400 hover:text-rose-600 hover:bg-rose-50 rounded-md transition-colors"
                        title="Broadcast STAT Critical Alert to Attending Physician"
                      >
                        <Flag className="w-3.5 h-3.5" />
                      </button>

                      {test.sampleStatus === 'Certified' && (
                        <span className="text-[11px] font-bold text-emerald-600 inline-flex items-center gap-1">
                          <Check className="w-3.5 h-3.5" /> Certified
                        </span>
                      )}

                    </div>
                  </td>

                </tr>
              ))}
            </tbody>
          </table>
        </div>

      </div>

      {/* ENTER RESULTS MODAL */}
      {resultModalTest && (
        <div className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl border border-slate-200 animate-in fade-in zoom-in-95 duration-150">
            <h3 className="text-lg font-bold text-slate-900 mb-1">Verify &amp; Certify Findings</h3>
            <p className="text-xs text-slate-500 mb-4">
              Enter verified laboratory values for Order #{resultModalTest.orderId} ({resultModalTest.patientName}).
            </p>

            <form onSubmit={handleSaveResults} className="space-y-3.5">
              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Serum Ceruloplasmin (mg/dL)</label>
                <input
                  type="number"
                  step="0.1"
                  required
                  value={resultInputs.ceruloplasmin}
                  onChange={(e) => setResultInputs({ ...resultInputs, ceruloplasmin: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none focus:ring-1 focus:ring-emerald-500"
                />
                <span className="text-[10px] text-slate-400">Normal Reference: 20.0 - 40.0 mg/dL</span>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">24h Urinary Copper Excretion (µg/24h)</label>
                <input
                  type="number"
                  step="0.1"
                  required
                  value={resultInputs.copper}
                  onChange={(e) => setResultInputs({ ...resultInputs, copper: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none focus:ring-1 focus:ring-emerald-500"
                />
                <span className="text-[10px] text-slate-400">Normal Reference: &lt; 40.0 µg/24h</span>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Alanine Aminotransferase ALT (U/L)</label>
                <input
                  type="number"
                  required
                  value={resultInputs.alt}
                  onChange={(e) => setResultInputs({ ...resultInputs, alt: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none focus:ring-1 focus:ring-emerald-500"
                />
                <span className="text-[10px] text-slate-400">Normal Reference: &lt; 35 U/L</span>
              </div>

              <div className="flex items-center justify-end gap-2 pt-4 border-t border-slate-200 mt-4">
                <button
                  type="button"
                  onClick={() => setResultModalTest(null)}
                  className="px-3.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 rounded-lg"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-1.5 text-xs font-bold bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg shadow-sm"
                >
                  Certify &amp; Publish Findings
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

    </div>
  );
}
