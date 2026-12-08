import type { UserLoginRequest, UserRegisterRequest } from "../types/api";

const EMAIL_PATTERN = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

export interface ValidationOutcome<T> {
  payload: T | null;
  error: string | null;
}

export function validateLoginForm(
  email: string,
  password: string
): ValidationOutcome<UserLoginRequest> {
  const normalizedEmail = email.trim().toLowerCase();
  if (!normalizedEmail) {
    return { payload: null, error: "Email address is required." };
  }
  if (!EMAIL_PATTERN.test(normalizedEmail)) {
    return { payload: null, error: "Enter a valid email address." };
  }
  if (!password) {
    return { payload: null, error: "Password is required." };
  }
  if (password.length > 128) {
    return { payload: null, error: "Password cannot exceed 128 characters." };
  }
  return {
    payload: { email: normalizedEmail, password },
    error: null,
  };
}

export function validateRegisterForm(
  email: string,
  password: string,
  fullName: string
): ValidationOutcome<UserRegisterRequest> {
  const normalizedEmail = email.trim().toLowerCase();
  if (!normalizedEmail) {
    return { payload: null, error: "Email address is required." };
  }
  if (!EMAIL_PATTERN.test(normalizedEmail)) {
    return { payload: null, error: "Enter a valid email address." };
  }
  if (password.length < 8) {
    return {
      payload: null,
      error: "Password must be at least 8 characters long.",
    };
  }
  if (password.length > 128) {
    return { payload: null, error: "Password cannot exceed 128 characters." };
  }
  const cleanedName = fullName.trim();
  if (cleanedName.length > 255) {
    return { payload: null, error: "Full name cannot exceed 255 characters." };
  }
  return {
    payload: {
      email: normalizedEmail,
      password,
      full_name: cleanedName || null,
    },
    error: null,
  };
}
