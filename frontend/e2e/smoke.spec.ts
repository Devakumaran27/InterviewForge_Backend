import { expect, test } from "@playwright/test";

test("loads landing page and offline demo badge", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("InterviewForge AI")).toBeVisible();
  await expect(page.getByTestId("offline-demo-badge")).toBeVisible();
});
