import React, { createContext, useContext, useState, useEffect } from 'react';

const AuthContext = createContext();

export const DEMO_USERS = {
  admin: {
    id: 'usr-admin-01',
    username: 'admin',
    password: 'AdminPassword123!',
    name: 'Dr. Sarah Lin, MD',
    title: 'Chief Medical Officer & Hospital Admin',
    role: 'admin',
    department: 'Hospital Administration & Governance',
    avatar: 'SL',
    badgeColor: 'bg-purple-100 text-purple-800 border-purple-200'
  },
  clinician: {
    id: 'usr-clinician-01',
    username: 'clinician',
    password: 'ClinicianPassword123!',
    name: 'Dr. Marcus Vance, MD',
    title: 'Attending Hepatologist & Clinical Lead',
    role: 'clinician',
    department: 'Gastroenterology & Hepatology',
    avatar: 'MV',
    badgeColor: 'bg-blue-100 text-blue-800 border-blue-200'
  },
  lab_staff: {
    id: 'usr-lab-01',
    username: 'lab_staff',
    password: 'LabstaffPassword123!',
    name: 'Elena Rostova, MLS',
    title: 'Senior Laboratory Diagnostic Specialist',
    role: 'lab_staff',
    department: 'Pathology & Clinical Biochemistry',
    avatar: 'ER',
    badgeColor: 'bg-emerald-100 text-emerald-800 border-emerald-200'
  },
  technician: {
    id: 'usr-tech-01',
    username: 'technician',
    password: 'TechnicianPassword123!',
    name: 'Alex Rivera, CBET',
    title: 'Lead Biomedical Equipment & Systems Technician',
    role: 'technician',
    department: 'Biomedical Engineering & Imaging Ops',
    avatar: 'AR',
    badgeColor: 'bg-cyan-100 text-cyan-800 border-cyan-200'
  }
};

export const getRoleHome = (role) => {
  const normalized = (role || '').toLowerCase();
  switch (normalized) {
    case 'admin':
      return '/admin/home';
    case 'clinician':
      return '/clinician/home';
    case 'lab_staff':
      return '/lab/home';
    case 'technician':
      return '/technician/home';
    default:
      return '/login';
  }
};

export function AuthProvider({ children }) {
  const [currentUser, setCurrentUser] = useState(() => {
    try {
      const stored = localStorage.getItem('healthcare_auth_session');
      if (stored) {
        const parsed = JSON.parse(stored);
        if (parsed && parsed.role && DEMO_USERS[parsed.role]) {
          return parsed;
        }
      }
    } catch (e) {
      console.warn('Failed to parse auth session:', e);
    }
    return null;
  });

  const [notificationCount, setNotificationCount] = useState(3);

  // Sync session to localStorage
  useEffect(() => {
    if (currentUser) {
      localStorage.setItem('healthcare_auth_session', JSON.stringify(currentUser));
    } else {
      localStorage.removeItem('healthcare_auth_session');
    }
  }, [currentUser]);

  // Login handler accepting role key or credentials
  const login = (roleOrUsername, password) => {
    const key = (roleOrUsername || '').toLowerCase().trim();

    // Check if directly matched a role key
    if (DEMO_USERS[key]) {
      const user = DEMO_USERS[key];
      setCurrentUser(user);
      return { success: true, user, redirectTo: getRoleHome(user.role) };
    }

    // Check credentials against demo users
    const matched = Object.values(DEMO_USERS).find(
      (u) => u.username.toLowerCase() === key && (!password || u.password === password)
    );

    if (matched) {
      setCurrentUser(matched);
      return { success: true, user: matched, redirectTo: getRoleHome(matched.role) };
    }

    return { success: false, error: 'Invalid username or password. Use demo quick-login.' };
  };

  const logout = () => {
    setCurrentUser(null);
    localStorage.removeItem('healthcare_auth_session');
  };

  return (
    <AuthContext.Provider
      value={{
        currentUser,
        login,
        logout,
        getRoleHome,
        notificationCount,
        setNotificationCount,
        isAuthenticated: !!currentUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}
