import { setupWorker } from "msw/browser";
import { interviewHandlers } from "@/mocks/handlers/interviewHandlers";

export const worker = setupWorker(...interviewHandlers);
