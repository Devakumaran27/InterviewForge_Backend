import { setupServer } from "msw/node";
import { interviewHandlers } from "@/mocks/handlers/interviewHandlers";

export const server = setupServer(...interviewHandlers);
