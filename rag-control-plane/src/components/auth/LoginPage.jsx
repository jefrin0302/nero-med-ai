import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth, DEMO_USERS, getRoleHome } from '../../context/AuthContext';
import {
  Activity,
  ShieldCheck,
  Stethoscope,
  FlaskConical,
  Wrench,
  Lock,
  User,
  ArrowRight,
  CheckCircle,
  AlertCircle
} from 'lucide-react';

export default function LoginPage() {
  const { login, currentUser, isAuthenticated } = useAuth();
  const navigate = useNavigate();

  const [username, setUsername] = useState('admin');
  const [password, setPassword] = useState('AdminPassword123!');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  // If already authenticated, immediately route to user's exact role home
  useEffect(() => {
    if (isAuthenticated && currentUser) {
      navigate(getRoleHome(currentUser.role), { replace: true });
    }
  }, [isAuthenticated, currentUser, navigate]);

  const handleRoleQuickSelect = (roleKey) => {
    const user = DEMO_USERS[roleKey];
    if (user) {
      setUsername(user.username);
      setPassword(user.password);
      setError('');
    }
  };

  const handleOneClickLogin = (roleKey) => {
    setLoading(true);
    setError('');
    const result = login(roleKey);
    if (result.success) {
      // CRITICAL ROUTING RULE: Immediately redirect to exact role Home route
      navigate(result.redirectTo, { replace: true });
    } else {
      setError(result.error);
      setLoading(false);
    }
  };

  const handleFormSubmit = (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');

    const result = login(username, password);
    if (result.success) {
      // CRITICAL ROUTING RULE: Immediately redirect to exact role Home route
      navigate(result.redirectTo, { replace: true });
    } else {
      setError(result.error);
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 flex flex-col justify-center py-12 sm:px-6 lg:px-8 relative overflow-hidden">

      {/* BACKGROUND DECORATIVE ELEMENTS */}
      <div className="absolute inset-0 z-0 opacity-20 pointer-events-none">
        <div className="absolute -top-40 -right-40 w-96 h-96 bg-indigo-600 rounded-full blur-3xl" />
        <div className="absolute -bottom-40 -left-40 w-96 h-96 bg-blue-600 rounded-full blur-3xl" />
      </div>

      <div className="sm:mx-auto sm:w-full sm:max-w-md relative z-10 text-center">
        <div className="inline-flex w-14 h-14 rounded-2xl bg-gradient-to-tr from-indigo-600 to-blue-500 items-center justify-center text-white shadow-xl shadow-indigo-500/25 mb-4">
          <Activity className="w-8 h-8" />
        </div>
        <h2 className="text-2xl sm:text-3xl font-black text-white tracking-tight">
          NeuroMed Healthcare CDSS
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Role-Based Healthcare Dashboard &amp; Clinical Decision Support
        </p>
      </div>

      <div className="mt-8 sm:mx-auto sm:w-full sm:max-w-md relative z-10 px-4 sm:px-0">
        <div className="bg-white py-8 px-6 shadow-2xl rounded-2xl sm:px-10 border border-slate-200">

          {/* QUICK DEMO LOGIN SELECTOR */}
          <div className="mb-6">
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                1-Click Quick Demo Login
              </span>
              <span className="text-[10px] bg-indigo-50 text-indigo-700 font-bold px-2 py-0.5 rounded-full border border-indigo-100">
                4 Roles Available
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2" id="demo-role-selector">

              {/* Admin Button */}
              <button
                type="button"
                id="demo-login-admin"
                onClick={() => handleOneClickLogin('admin')}
                className="flex items-center gap-2.5 p-2.5 rounded-xl border border-purple-200 bg-purple-50/50 hover:bg-purple-100/70 text-left transition-all group"
              >
                <div className="w-8 h-8 rounded-lg bg-purple-600 text-white flex items-center justify-center shrink-0 shadow-xs">
                  <ShieldCheck className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900 group-hover:text-purple-700">Admin</div>
                  <div className="text-[10px] text-slate-500 truncate">Dr. Sarah Lin</div>
                </div>
              </button>

              {/* Clinician Button */}
              <button
                type="button"
                id="demo-login-clinician"
                onClick={() => handleOneClickLogin('clinician')}
                className="flex items-center gap-2.5 p-2.5 rounded-xl border border-blue-200 bg-blue-50/50 hover:bg-blue-100/70 text-left transition-all group"
              >
                <div className="w-8 h-8 rounded-lg bg-blue-600 text-white flex items-center justify-center shrink-0 shadow-xs">
                  <Stethoscope className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900 group-hover:text-blue-700">Clinician</div>
                  <div className="text-[10px] text-slate-500 truncate">Dr. M. Vance</div>
                </div>
              </button>

              {/* Lab Staff Button */}
              <button
                type="button"
                id="demo-login-lab"
                onClick={() => handleOneClickLogin('lab_staff')}
                className="flex items-center gap-2.5 p-2.5 rounded-xl border border-emerald-200 bg-emerald-50/50 hover:bg-emerald-100/70 text-left transition-all group"
              >
                <div className="w-8 h-8 rounded-lg bg-emerald-600 text-white flex items-center justify-center shrink-0 shadow-xs">
                  <FlaskConical className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900 group-hover:text-emerald-700">Lab Staff</div>
                  <div className="text-[10px] text-slate-500 truncate">Elena Rostova</div>
                </div>
              </button>

              {/* Technician Button */}
              <button
                type="button"
                id="demo-login-technician"
                onClick={() => handleOneClickLogin('technician')}
                className="flex items-center gap-2.5 p-2.5 rounded-xl border border-cyan-200 bg-cyan-50/50 hover:bg-cyan-100/70 text-left transition-all group"
              >
                <div className="w-8 h-8 rounded-lg bg-cyan-600 text-white flex items-center justify-center shrink-0 shadow-xs">
                  <Wrench className="w-4 h-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-bold text-slate-900 group-hover:text-cyan-700">Technician</div>
                  <div className="text-[10px] text-slate-500 truncate">Alex Rivera</div>
                </div>
              </button>

            </div>
          </div>

          <div className="relative my-5">
            <div className="absolute inset-0 flex items-center">
              <div className="w-full border-t border-slate-200" />
            </div>
            <div className="relative flex justify-center text-xs uppercase">
              <span className="bg-white px-3 text-slate-400 font-semibold tracking-wider">
                Or Sign In with Credentials
              </span>
            </div>
          </div>

          {/* ERROR ALERT */}
          {error && (
            <div className="mb-4 p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-700 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-500" />
              <span>{error}</span>
            </div>
          )}

          {/* CREDENTIALS FORM */}
          <form onSubmit={handleFormSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1">
                Username / Role Identifier
              </label>
              <div className="relative">
                <User className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  id="login-username-input"
                  type="text"
                  required
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="admin, clinician, lab_staff, or technician"
                  className="w-full pl-9 pr-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-800 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1">
                Password
              </label>
              <div className="relative">
                <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  id="login-password-input"
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••••••"
                  className="w-full pl-9 pr-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-800 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                />
              </div>
            </div>

            <button
              type="submit"
              id="login-submit-btn"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-4 bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-bold rounded-lg shadow-md shadow-indigo-200 transition-all disabled:opacity-50"
            >
              <span>{loading ? 'Authenticating...' : 'Sign In to Dashboard'}</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>

          {/* PREFILL BUTTONS HELPER */}
          <div className="mt-4 pt-4 border-t border-slate-100 flex items-center justify-center gap-2 text-[11px] text-slate-400">
            <span>Pre-fill:</span>
            <button type="button" onClick={() => handleRoleQuickSelect('admin')} className="text-indigo-600 hover:underline font-semibold">Admin</button>
            <span>•</span>
            <button type="button" onClick={() => handleRoleQuickSelect('clinician')} className="text-blue-600 hover:underline font-semibold">Clinician</button>
            <span>•</span>
            <button type="button" onClick={() => handleRoleQuickSelect('lab_staff')} className="text-emerald-600 hover:underline font-semibold">Lab</button>
            <span>•</span>
            <button type="button" onClick={() => handleRoleQuickSelect('technician')} className="text-cyan-600 hover:underline font-semibold">Tech</button>
          </div>

        </div>
      </div>

    </div>
  );
}
