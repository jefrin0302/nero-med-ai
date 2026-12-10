import React from 'react';
import { Navigate, Outlet } from 'react-router-dom';
import { useAuth, getRoleHome } from '../context/AuthContext';

/**
 * Strict Role-Based Access Control Route Guard.
 * - If unauthenticated -> Redirects to /login
 * - If authenticated with wrong role -> Immediately redirects to the user's own /<role>/home
 */
export default function ProtectedRoute({ allowedRoles = [] }) {
  const { currentUser, isAuthenticated } = useAuth();

  if (!isAuthenticated || !currentUser) {
    return <Navigate to="/login" replace />;
  }

  // Strict RBAC: If current user's role is not allowed on this route, redirect directly to their own role home
  if (allowedRoles.length > 0 && !allowedRoles.includes(currentUser.role)) {
    const userHome = getRoleHome(currentUser.role);
    return <Navigate to={userHome} replace />;
  }

  return <Outlet />;
}
