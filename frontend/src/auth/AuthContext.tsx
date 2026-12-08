import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  apiClient,
  clearStoredToken,
  getStoredToken,
  setStoredToken,
  setUnauthorizedHandler,
} from "../api/client";
import type {
  TokenResponse,
  UserLoginRequest,
  UserRegisterRequest,
  UserResponse,
} from "../types/api";

export interface AuthContextValue {
  user: UserResponse | null;
  initializing: boolean;
  sessionNotice: string | null;
  clearSessionNotice: () => void;
  login: (payload: UserLoginRequest) => Promise<UserResponse>;
  register: (payload: UserRegisterRequest) => Promise<UserResponse>;
  logout: () => void;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<UserResponse | null>(null);
  const [initializing, setInitializing] = useState<boolean>(true);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const sessionEpochRef = useRef(0);

  useEffect(() => {
    const unsubscribe = setUnauthorizedHandler(() => {
      sessionEpochRef.current += 1;
      setUser(null);
      setInitializing(false);
      setSessionNotice("Your session expired or is no longer valid. Please sign in again.");
    });
    return unsubscribe;
  }, []);

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      setUser(null);
      setInitializing(false);
      return;
    }

    const controller = new AbortController();
    const restoreEpoch = sessionEpochRef.current;

    apiClient
      .getMe({ signal: controller.signal })
      .then((verifiedUser) => {
        if (
          controller.signal.aborted ||
          sessionEpochRef.current !== restoreEpoch ||
          getStoredToken() !== token
        ) {
          return;
        }
        setUser(verifiedUser);
        setSessionNotice(null);
      })
      .catch(() => {
        if (controller.signal.aborted || sessionEpochRef.current !== restoreEpoch) {
          return;
        }
        if (getStoredToken() === token) {
          clearStoredToken();
        }
        setUser(null);
      })
      .finally(() => {
        if (!controller.signal.aborted && sessionEpochRef.current === restoreEpoch) {
          setInitializing(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, []);

  const establishSession = useCallback(
    async (tokenPromise: Promise<TokenResponse>): Promise<UserResponse> => {
      const opEpoch = ++sessionEpochRef.current;
      const tokenResponse = await tokenPromise;
      setStoredToken(tokenResponse.access_token);

      try {
        const verifiedUser = await apiClient.getMe();
        if (
          sessionEpochRef.current !== opEpoch ||
          getStoredToken() !== tokenResponse.access_token
        ) {
          return verifiedUser;
        }
        setUser(verifiedUser);
        setSessionNotice(null);
        setInitializing(false);
        return verifiedUser;
      } catch (err) {
        if (getStoredToken() === tokenResponse.access_token) {
          clearStoredToken();
        }
        if (sessionEpochRef.current === opEpoch) {
          setUser(null);
        }
        throw err;
      }
    },
    []
  );

  const login = useCallback(
    (payload: UserLoginRequest) => establishSession(apiClient.login(payload)),
    [establishSession]
  );

  const register = useCallback(
    (payload: UserRegisterRequest) => establishSession(apiClient.register(payload)),
    [establishSession]
  );

  const logout = useCallback(() => {
    sessionEpochRef.current += 1;
    clearStoredToken();
    setUser(null);
    setSessionNotice(null);
    setInitializing(false);
  }, []);

  const clearSessionNotice = useCallback(() => {
    setSessionNotice(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      initializing,
      sessionNotice,
      clearSessionNotice,
      login,
      register,
      logout,
    }),
    [user, initializing, sessionNotice, clearSessionNotice, login, register, logout]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider.");
  }
  return ctx;
}
