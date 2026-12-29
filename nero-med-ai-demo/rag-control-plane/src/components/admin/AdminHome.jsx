import React, { useState } from 'react';
import { 
  Users, 
  UserCheck, 
  FlaskConical, 
  Wrench, 
  UserPlus, 
  Shield, 
  Search, 
  Clock, 
  CheckCircle2, 
  XCircle,
  Filter,
  Plus
} from 'lucide-react';

const INITIAL_STAFF = [
  { id: 'usr-001', name: 'Dr. Marcus Vance, MD', role: 'clinician', department: 'Hepatology', status: 'Active', email: 'm.vance@hospital.org' },
  { id: 'usr-002', name: 'Elena Rostova, MLS', role: 'lab_staff', department: 'Biochemistry', status: 'Active', email: 'e.rostova@hospital.org' },
  { id: 'usr-003', name: 'Alex Rivera, CBET', role: 'technician', department: 'Biomedical Imaging', status: 'Active', email: 'a.rivera@hospital.org' },
  { id: 'usr-004', name: 'Dr. Chloe Bennett, MD', role: 'clinician', department: 'Pediatrics', status: 'Active', email: 'c.bennett@hospital.org' },
  { id: 'usr-005', name: 'Liam O’Connor', role: 'lab_staff', department: 'Hematology', status: 'Inactive', email: 'l.oconnor@hospital.org' },
  { id: 'usr-006', name: 'Devon Patel', role: 'technician', department: 'Radiology Systems', status: 'Active', email: 'd.patel@hospital.org' },
];

const INITIAL_AUDIT_LOGS = [
  { id: 'log-1', timestamp: '10:14 AM', user: 'Dr. Marcus Vance', role: 'clinician', action: 'PATIENT_ASSESSMENT_COMPLETE', details: 'Wilson score calculated for Patient #P-9042', level: 'info' },
  { id: 'log-2', timestamp: '09:58 AM', user: 'Elena Rostova', role: 'lab_staff', action: 'LAB_CRITICAL_FLAG_ISSUED', details: 'Elevated 24h Urine Copper (184 µg/dL) flagged for #P-8812', level: 'warning' },
  { id: 'log-3', timestamp: '09:30 AM', user: 'Alex Rivera', role: 'technician', action: 'EQUIPMENT_CALIBRATION_CERTIFIED', details: 'Siemens 3T MRI certified for neuro-imaging batch', level: 'info' },
  { id: 'log-4', timestamp: '08:45 AM', user: 'Dr. Sarah Lin', role: 'admin', action: 'RBAC_ROLE_POLICY_UPDATED', details: 'Added 2FA enforcement to Clinical Intake portals', level: 'security' },
];

export default function AdminHome() {
  const [staffList, setStaffList] = useState(INITIAL_STAFF);
  const [auditLogs, setAuditLogs] = useState(INITIAL_AUDIT_LOGS);
  const [searchTerm, setSearchTerm] = useState('');
  const [roleFilter, setRoleFilter] = useState('ALL');
  const [showAddModal, setShowAddModal] = useState(false);
  const [newStaff, setNewStaff] = useState({ name: '', role: 'clinician', department: '', email: '' });

  const toggleStaffStatus = (id) => {
    setStaffList(prev => prev.map(s => {
      if (s.id === id) {
        const nextStatus = s.status === 'Active' ? 'Inactive' : 'Active';
        return { ...s, status: nextStatus };
      }
      return s;
    }));
  };

  const handleAddUser = (e) => {
    e.preventDefault();
    if (!newStaff.name) return;
    const added = {
      id: `usr-${Date.now().toString().slice(-3)}`,
      ...newStaff,
      status: 'Active',
      email: newStaff.email || `${newStaff.name.toLowerCase().replace(/\s+/g, '.')}@hospital.org`
    };
    setStaffList([added, ...staffList]);
    setAuditLogs([
      {
        id: `log-${Date.now()}`,
        timestamp: 'Just now',
        user: 'Admin',
        role: 'admin',
        action: 'STAFF_ACCOUNT_PROVISIONED',
        details: `Created new ${newStaff.role} account for ${newStaff.name}`,
        level: 'info'
      },
      ...auditLogs
    ]);
    setShowAddModal(false);
    setNewStaff({ name: '', role: 'clinician', department: '', email: '' });
  };

  const filteredStaff = staffList.filter(s => {
    const matchesSearch = s.name.toLowerCase().includes(searchTerm.toLowerCase()) || 
                          s.department.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesRole = roleFilter === 'ALL' || s.role.toUpperCase() === roleFilter;
    return matchesSearch && matchesRole;
  });

  return (
    <div className="space-y-6 animate-in fade-in duration-200">
      
      {/* PAGE HEADER */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-black text-slate-900 tracking-tight">Hospital Administration &amp; Governance</h1>
          <p className="text-sm text-slate-500">Executive observability, hospital staff accounts, and hospital-wide audit logging.</p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            id="admin-add-user-btn"
            onClick={() => setShowAddModal(true)}
            className="inline-flex items-center gap-1.5 px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-bold rounded-lg shadow-sm shadow-indigo-200 transition-all"
          >
            <UserPlus className="w-4 h-4" />
            + Add Staff User
          </button>
          <button
            type="button"
            id="admin-permissions-btn"
            onClick={() => alert('RBAC Permissions Policy: Least-privilege matrix enforced across Clinician, Lab Staff, Technician, and Admin roles.')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-white hover:bg-slate-50 text-slate-700 text-xs font-bold rounded-lg border border-slate-200 shadow-2xs transition-all"
          >
            <Shield className="w-4 h-4 text-purple-600" />
            Manage Permissions
          </button>
        </div>
      </div>

      {/* KPI SUMMARY CARDS */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        
        {/* Total Staff */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs relative overflow-hidden">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Total Staff</span>
            <div className="w-8 h-8 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center">
              <Users className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="admin-kpi-total-staff">
            142
          </div>
          <p className="mt-1 text-xs text-slate-500 flex items-center gap-1">
            <span className="text-emerald-600 font-semibold">+6 onboarding</span> across 12 depts
          </p>
        </div>

        {/* Active Clinicians */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs relative overflow-hidden">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Active Clinicians</span>
            <div className="w-8 h-8 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
              <UserCheck className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="admin-kpi-clinicians">
            38
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Attending physicians &amp; fellows
          </p>
        </div>

        {/* Lab Staff Online */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs relative overflow-hidden">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Lab Staff Online</span>
            <div className="w-8 h-8 rounded-lg bg-emerald-50 text-emerald-600 flex items-center justify-center">
              <FlaskConical className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="admin-kpi-lab-staff">
            19
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Biochemistry &amp; Pathology shifts
          </p>
        </div>

        {/* Technicians On-Duty */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-2xs relative overflow-hidden">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">Technicians On-Duty</span>
            <div className="w-8 h-8 rounded-lg bg-cyan-50 text-cyan-600 flex items-center justify-center">
              <Wrench className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 text-3xl font-black text-slate-900" id="admin-kpi-technicians">
            14
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Equipment &amp; MRI operations
          </p>
        </div>

      </div>

      {/* USER MANAGEMENT & AUDIT LOGS GRID */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* USER MANAGEMENT TABLE (2 COLS) */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 shadow-2xs overflow-hidden">
          <div className="p-4 sm:p-5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
                <Users className="w-4 h-4 text-indigo-600" /> Staff Directory &amp; RBAC Control
              </h2>
              <p className="text-xs text-slate-500">Manage hospital roles, credentials, and access authorization.</p>
            </div>
            
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
                <input
                  type="text"
                  placeholder="Search staff or dept..."
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  className="pl-8 pr-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:ring-1 focus:ring-indigo-500 w-44"
                />
              </div>

              <select
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value)}
                className="px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-700 font-medium focus:outline-none focus:ring-1 focus:ring-indigo-500"
              >
                <option value="ALL">All Roles</option>
                <option value="CLINICIAN">Clinician</option>
                <option value="LAB_STAFF">Lab Staff</option>
                <option value="TECHNICIAN">Technician</option>
                <option value="ADMIN">Admin</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs" id="admin-user-table">
              <thead className="bg-slate-50/80 text-slate-500 font-bold uppercase tracking-wider text-[10px] border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3">Staff Member</th>
                  <th className="px-4 py-3">Role</th>
                  <th className="px-4 py-3">Department</th>
                  <th className="px-4 py-3">Account Status</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredStaff.map((staff) => (
                  <tr key={staff.id} className="hover:bg-slate-50/60 transition-colors">
                    <td className="px-5 py-3.5">
                      <div className="font-bold text-slate-900">{staff.name}</div>
                      <div className="text-[11px] text-slate-400">{staff.email}</div>
                    </td>
                    <td className="px-4 py-3.5">
                      <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider border ${
                        staff.role === 'clinician' ? 'bg-blue-50 text-blue-700 border-blue-200' :
                        staff.role === 'lab_staff' ? 'bg-emerald-50 text-emerald-700 border-emerald-200' :
                        staff.role === 'technician' ? 'bg-cyan-50 text-cyan-700 border-cyan-200' :
                        'bg-purple-50 text-purple-700 border-purple-200'
                      }`}>
                        {staff.role}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 text-slate-600 font-medium">
                      {staff.department}
                    </td>
                    <td className="px-4 py-3.5">
                      <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                        staff.status === 'Active' ? 'text-emerald-700 bg-emerald-50' : 'text-slate-500 bg-slate-100'
                      }`}>
                        <span className={`w-1.5 h-1.5 rounded-full ${staff.status === 'Active' ? 'bg-emerald-500' : 'bg-slate-400'}`} />
                        {staff.status}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 text-right">
                      <button
                        type="button"
                        onClick={() => toggleStaffStatus(staff.id)}
                        className={`text-xs font-semibold px-2.5 py-1 rounded-md transition-colors ${
                          staff.status === 'Active'
                            ? 'text-rose-600 hover:bg-rose-50'
                            : 'text-emerald-600 hover:bg-emerald-50'
                        }`}
                      >
                        {staff.status === 'Active' ? 'Deactivate' : 'Activate'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* SYSTEM AUDIT LOGS FEED (1 COL) */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-2xs p-5 flex flex-col">
          <div className="flex items-center justify-between pb-3 border-b border-slate-200 mb-4">
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <Clock className="w-4 h-4 text-purple-600" /> System Audit Logs
            </h2>
            <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider">Live Feed</span>
          </div>

          <div className="space-y-3.5 flex-1 overflow-y-auto max-h-[380px] pr-1" id="admin-audit-feed">
            {auditLogs.map((log) => (
              <div key={log.id} className="p-3 rounded-lg bg-slate-50 border border-slate-150 hover:bg-slate-100/60 transition-colors">
                <div className="flex items-center justify-between mb-1">
                  <span className="font-bold text-xs text-slate-800">{log.user}</span>
                  <span className="text-[10px] text-slate-400 font-mono">{log.timestamp}</span>
                </div>
                <div className="text-[10px] font-bold uppercase tracking-wider text-indigo-600 font-mono mb-1">
                  {log.action}
                </div>
                <p className="text-xs text-slate-600 leading-relaxed">
                  {log.details}
                </p>
              </div>
            ))}
          </div>

          <div className="pt-4 border-t border-slate-200 mt-4 text-center">
            <button
              type="button"
              onClick={() => alert('Full tamper-evident audit logs exported to HIPAA Compliance Archive.')}
              className="text-xs font-bold text-indigo-600 hover:text-indigo-800 transition-colors"
            >
              Export Audit Ledger (.JSONL) →
            </button>
          </div>
        </div>

      </div>

      {/* ADD STAFF MODAL */}
      {showAddModal && (
        <div className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl border border-slate-200 animate-in fade-in zoom-in-95 duration-150">
            <h3 className="text-lg font-bold text-slate-900 mb-1">Provision New Hospital Staff</h3>
            <p className="text-xs text-slate-500 mb-4">Assign role and initialize clinical directory privileges.</p>

            <form onSubmit={handleAddUser} className="space-y-3.5">
              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Full Name</label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Dr. Julian Vance"
                  value={newStaff.name}
                  onChange={(e) => setNewStaff({ ...newStaff, name: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:ring-1 focus:ring-indigo-500 outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Role Assignment</label>
                <select
                  value={newStaff.role}
                  onChange={(e) => setNewStaff({ ...newStaff, role: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:ring-1 focus:ring-indigo-500 outline-none"
                >
                  <option value="clinician">Clinician (Physician / Fellow)</option>
                  <option value="lab_staff">Lab Staff (Specialist / Analyst)</option>
                  <option value="technician">Technician (Biomedical / Imaging)</option>
                  <option value="admin">Administrator (Hospital Admin)</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 mb-1">Department</label>
                <input
                  type="text"
                  placeholder="e.g. Hepatology / Diagnostic Lab"
                  value={newStaff.department}
                  onChange={(e) => setNewStaff({ ...newStaff, department: e.target.value })}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg focus:ring-1 focus:ring-indigo-500 outline-none"
                />
              </div>

              <div className="flex items-center justify-end gap-2 pt-4 border-t border-slate-200 mt-4">
                <button
                  type="button"
                  onClick={() => setShowAddModal(false)}
                  className="px-3.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 rounded-lg"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-1.5 text-xs font-bold bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg shadow-sm"
                >
                  Create Staff Account
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

    </div>
  );
}
