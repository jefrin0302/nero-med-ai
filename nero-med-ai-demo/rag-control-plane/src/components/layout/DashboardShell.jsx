import React, { useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { 
  Activity, 
  Bell, 
  LogOut, 
  Home, 
  Users, 
  FileText, 
  ShieldCheck, 
  Stethoscope, 
  Calendar, 
  FlaskConical, 
  Microscope, 
  Wrench, 
  Cpu, 
  CheckCircle,
  AlertTriangle,
  ChevronDown
} from 'lucide-react';

export default function DashboardShell({ children }) {
  const { currentUser, logout, notificationCount } = useAuth();
  const navigate = useNavigate();
  const [showNotifications, setShowNotifications] = useState(false);

  const handleLogout = () => {
    logout();
    navigate('/login', { replace: true });
  };

  if (!currentUser) return null;

  // Role Navigation Items - "Home" is ALWAYS the first item
  const getNavItems = () => {
    switch (currentUser.role) {
      case 'admin':
        return [
          { name: 'Home', path: '/admin/home', icon: Home },
          { name: 'Staff Directory', path: '/admin/staff', icon: Users },
          { name: 'Audit Logs', path: '/admin/audit', icon: ShieldCheck },
          { name: 'Governance', path: '/admin/governance', icon: FileText },
        ];
      case 'clinician':
        return [
          { name: 'Home', path: '/clinician/home', icon: Home },
          { name: 'Patient Queue', path: '/clinician/patients', icon: Users },
          { name: 'Consultations', path: '/clinician/consults', icon: Stethoscope },
          { name: 'Appointments', path: '/clinician/appointments', icon: Calendar },
        ];
      case 'lab_staff':
        return [
          { name: 'Home', path: '/lab/home', icon: Home },
          { name: 'Test Queue', path: '/lab/tests', icon: FlaskConical },
          { name: 'Specimen Registry', path: '/lab/specimens', icon: Microscope },
          { name: 'TAT Reports', path: '/lab/reports', icon: Activity },
        ];
      case 'technician':
        return [
          { name: 'Home', path: '/technician/home', icon: Home },
          { name: 'Equipment Grid', path: '/technician/equipment', icon: Cpu },
          { name: 'Scan Schedule', path: '/technician/scans', icon: Calendar },
          { name: 'Maintenance Tickets', path: '/technician/tickets', icon: Wrench },
        ];
      default:
        return [{ name: 'Home', path: `/${currentUser.role}/home`, icon: Home }];
    }
  };

  const navItems = getNavItems();

  const getRoleBadgeClasses = (role) => {
    switch (role) {
      case 'admin':
        return 'bg-purple-100 text-purple-800 border-purple-200';
      case 'clinician':
        return 'bg-blue-100 text-blue-800 border-blue-200';
      case 'lab_staff':
        return 'bg-emerald-100 text-emerald-800 border-emerald-200';
      case 'technician':
        return 'bg-cyan-100 text-cyan-800 border-cyan-200';
      default:
        return 'bg-slate-100 text-slate-800 border-slate-200';
    }
  };

  const sampleNotifications = [
    { id: 1, title: 'STAT Lab Order #LAB-8041', time: '5m ago', unread: true },
    { id: 2, title: 'MRI Scanner 2 calibration due in 1hr', time: '22m ago', unread: true },
    { id: 3, title: 'Clinical Note approved for John Doe', time: '1h ago', unread: false },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans">
      {/* PERSISTENT ENTERPRISE TOP HEADER */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40 shadow-xs">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between h-16">
            
            {/* BRAND LOGO */}
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-600 to-blue-600 flex items-center justify-center text-white shadow-md shadow-indigo-100">
                <Activity className="w-5 h-5" />
              </div>
              <div>
                <span className="text-lg font-black tracking-tight text-slate-900 flex items-center gap-1.5">
                  NeuroMed <span className="text-xs uppercase px-2 py-0.5 rounded-md bg-indigo-50 text-indigo-700 font-bold tracking-wider border border-indigo-100">Health</span>
                </span>
                <p className="text-[11px] text-slate-500 font-medium">Healthcare Decision Support &amp; Ops Platform</p>
              </div>
            </div>

            {/* USER PROFILE, ROLE BADGE, NOTIFICATIONS & LOGOUT */}
            <div className="flex items-center gap-3 sm:gap-4">
              
              {/* NOTIFICATION BELL */}
              <div className="relative">
                <button
                  type="button"
                  id="nav-notification-btn"
                  onClick={() => setShowNotifications(!showNotifications)}
                  className="relative p-2 text-slate-500 hover:text-slate-800 hover:bg-slate-100 rounded-lg transition-colors"
                  aria-label="View notifications"
                >
                  <Bell className="w-5 h-5" />
                  {notificationCount > 0 && (
                    <span className="absolute top-1 right-1 w-4 h-4 bg-rose-500 text-white text-[10px] font-bold rounded-full flex items-center justify-center">
                      {notificationCount}
                    </span>
                  )}
                </button>

                {/* Notifications Dropdown */}
                {showNotifications && (
                  <div className="absolute right-0 mt-2 w-80 bg-white border border-slate-200 rounded-xl shadow-xl z-50 overflow-hidden animate-in fade-in slide-in-from-top-2 duration-150">
                    <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex items-center justify-between">
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-600">Active Alerts</span>
                      <span className="text-[11px] text-indigo-600 font-semibold">{sampleNotifications.length} updates</span>
                    </div>
                    <div className="divide-y divide-slate-100 max-h-72 overflow-y-auto">
                      {sampleNotifications.map((n) => (
                        <div key={n.id} className="p-3 hover:bg-slate-50 transition-colors flex gap-2.5 items-start">
                          <div className="w-2 h-2 rounded-full bg-indigo-600 mt-1.5 shrink-0" />
                          <div className="flex-1 min-w-0">
                            <p className="text-xs font-semibold text-slate-800 truncate">{n.title}</p>
                            <p className="text-[11px] text-slate-400">{n.time}</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* USER PROFILE INFO */}
              <div className="hidden sm:flex items-center gap-3 pl-3 border-l border-slate-200">
                <div className="w-9 h-9 rounded-full bg-slate-100 border border-slate-300 flex items-center justify-center text-xs font-bold text-slate-700">
                  {currentUser.avatar || 'US'}
                </div>
                <div className="text-left">
                  <div className="text-xs font-bold text-slate-800 leading-tight">
                    {currentUser.name}
                  </div>
                  <div className="text-[11px] text-slate-500 leading-tight truncate max-w-[160px]">
                    {currentUser.title}
                  </div>
                </div>
              </div>

              {/* ROLE BADGE */}
              <span className={`inline-flex items-center px-2.5 py-1 rounded-full text-xs font-bold uppercase tracking-wider border shadow-xs ${getRoleBadgeClasses(currentUser.role)}`}>
                {currentUser.role}
              </span>

              {/* LOGOUT BUTTON */}
              <button
                type="button"
                id="header-logout-btn"
                onClick={handleLogout}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-slate-600 hover:text-rose-600 hover:bg-rose-50 border border-slate-200 hover:border-rose-200 rounded-lg transition-all"
                title="Sign out of healthcare portal"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span className="hidden md:inline">Logout</span>
              </button>

            </div>
          </div>
        </div>

        {/* ROLE SUB-NAVIGATION BAR (Home is first & active) */}
        <div className="bg-slate-50 border-t border-slate-200 px-4 sm:px-6 lg:px-8">
          <div className="max-w-7xl mx-auto flex items-center gap-1 overflow-x-auto py-1">
            {navItems.map((item, index) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  id={index === 0 ? 'nav-item-home' : undefined}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-2 px-3.5 py-2 text-xs font-bold rounded-lg transition-all whitespace-nowrap ${
                      isActive
                        ? 'bg-white text-indigo-600 shadow-xs border border-slate-200'
                        : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/70'
                    }`
                  }
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{item.name}</span>
                </NavLink>
              );
            })}
          </div>
        </div>
      </header>

      {/* MAIN CONTENT AREA */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {children}
      </main>

      {/* FOOTER */}
      <footer className="bg-white border-t border-slate-200 py-4 text-center text-xs text-slate-500">
        <p>NeuroMed AI Healthcare Dashboard — Role-Based Access Control System © 2026</p>
      </footer>
    </div>
  );
}
