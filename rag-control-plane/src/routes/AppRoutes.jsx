import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import { useAuth, getRoleHome } from '../context/AuthContext';
import ProtectedRoute from './ProtectedRoute';
import LoginPage from '../components/auth/LoginPage';
import DashboardShell from '../components/layout/DashboardShell';

// Role Home Components
import AdminHome from '../components/admin/AdminHome';
import ClinicianHome from '../components/clinician/ClinicianHome';
import LabStaffHome from '../components/lab/LabStaffHome';
import TechnicianHome from '../components/technician/TechnicianHome';

/**
 * Root Index Redirector:
 * - Unauthenticated -> Redirects to /login
 * - Authenticated -> Evaluates user role and immediately redirects to exact role Home route
 */
function RootIndexRedirect() {
  const { currentUser, isAuthenticated } = useAuth();
  if (!isAuthenticated || !currentUser) {
    return <Navigate to="/login" replace />;
  }
  return <Navigate to={getRoleHome(currentUser.role)} replace />;
}

export default function AppRoutes() {
  return (
    <Routes>
      {/* ROOT ROUTE */}
      <Route path="/" element={<RootIndexRedirect />} />

      {/* LOGIN ROUTE */}
      <Route path="/login" element={<LoginPage />} />

      {/* ADMIN RBAC ROUTES */}
      <Route element={<ProtectedRoute allowedRoles={['admin']} />}>
        <Route
          path="/admin/home"
          element={
            <DashboardShell>
              <AdminHome />
            </DashboardShell>
          }
        />
        <Route
          path="/admin/*"
          element={<Navigate to="/admin/home" replace />}
        />
      </Route>

      {/* CLINICIAN RBAC ROUTES */}
      <Route element={<ProtectedRoute allowedRoles={['clinician']} />}>
        <Route
          path="/clinician/home"
          element={
            <DashboardShell>
              <ClinicianHome />
            </DashboardShell>
          }
        />
        <Route
          path="/clinician/*"
          element={<Navigate to="/clinician/home" replace />}
        />
      </Route>

      {/* LAB STAFF RBAC ROUTES */}
      <Route element={<ProtectedRoute allowedRoles={['lab_staff']} />}>
        <Route
          path="/lab/home"
          element={
            <DashboardShell>
              <LabStaffHome />
            </DashboardShell>
          }
        />
        <Route
          path="/lab/*"
          element={<Navigate to="/lab/home" replace />}
        />
      </Route>

      {/* TECHNICIAN RBAC ROUTES */}
      <Route element={<ProtectedRoute allowedRoles={['technician']} />}>
        <Route
          path="/technician/home"
          element={
            <DashboardShell>
              <TechnicianHome />
            </DashboardShell>
          }
        />
        <Route
          path="/technician/*"
          element={<Navigate to="/technician/home" replace />}
        />
      </Route>

      {/* CATCH-ALL ROUTE */}
      <Route path="*" element={<RootIndexRedirect />} />
    </Routes>
  );
}
