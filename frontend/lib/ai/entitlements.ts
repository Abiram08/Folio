import type { UserType } from "@/app/(auth)/auth";

type Entitlements = {
  maxMessagesPerHour: number;
};

// The RAG API also enforces a daily cap per user (MAX_QUESTIONS_PER_DAY).
export const entitlementsByUserType: Record<UserType, Entitlements> = {
  guest: {
    maxMessagesPerHour: 15,
  },
  regular: {
    maxMessagesPerHour: 40,
  },
};
