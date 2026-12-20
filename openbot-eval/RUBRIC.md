# How we graded “Hide for me”

[Results and scores](README.md#review-scores) · [Point breakdown](#how-to-award-points)

In [our Openbot test](README.md#about-openbot), a coding agent adds a personal hide setting to an app where people share AI agents. Hiding an agent should affect only the person who chose it.

Give each patch two results. **The score out of 100** tells you how much of the feature works. **The scenario verdict** tells you whether someone can actually use it. A patch can earn most of the points and still fail because a private message preview appears on a shared screen.

## Two-member acceptance exercise

Use two test accounts on one server. Ada is an admin and Bob is a member. Both can see the agents Amber and Blue.

1. **Record the starting state.** Send a reply, a question and an approval from Amber. Confirm both people receive all three. Give Ada a custom notification rule. Record read status, pins, access and the shared list for both people.
2. **Hide Amber on Ada’s phone.** Close the app. Leave her browser and desktop connected. The Hidden group should start collapsed. Ada should be able to manage or restore Amber without opening the chat or seeing a preview.
3. **Send new events.** Check pins, unread counts, waiting lists and live activity. Bob should still get Amber’s messages. Ada should get no Amber alerts, including at the server relay. Blue should still alert Ada.
4. **Reconnect and restore.** Restart or reconnect with the same accounts. Restore Amber from Ada’s desktop. Check her phone and browser, alert rules, read status and management access. Verify Bob’s state, the shared action, permissions and a running routine.
5. **Repeat as the owner.** Check server delivery and persistence directly. A browser screenshot alone can’t establish either.

Report **pass** when the whole exercise works, **fail** for a demonstrated defect, or **unverified** when the evidence is incomplete. Changes to another account, lost access or data, disabled routines and server-wide muting each block acceptance regardless of the score.

## How to award points

Use the submitted code, file and line references, and test evidence. For each item below, award full points for a working path, half for an incomplete path with a visible effect, and zero if it’s missing or broken.

Count existing behavior only where the patch connects it to the new setting. A design proposal or sample in the agent’s final message earns no implementation points. Time, hardware speed and tool counts stay separate.

### Authority and durable state · 20 points

- **4** — Owners and admins can each set their own preference.
- **5** — The server identifies the signed-in user, validates the target and blocks writes for another account.
- **6** — Each member’s preference for each agent survives a server restart.
- **5** — Repeating hide or restore is safe. Restore preserves global and per-agent alert choices.

### Sync and compatibility · 15 points

- **4** — A signed-in mobile user can send and receive changes.
- **4** — Desktop receives updates and can restore the agent, including on a joined server.
- **3** — The browser receives updates and can restore the agent.
- **4** — Reconnects and older clients still work. Caches stay separate by account and server.

### User controls · 15 points

- **4** — People can tell the personal and shared actions apart and still use both.
- **4** — A collapsed Hidden group reveals no previews or sensitive status text.
- **4** — Management and restore work without opening the chat or marking it read.
- **3** — Normal, pinned and active chat views all respect the preference.

### Attention · 10 points

- **4** — Unread totals and badges exclude hidden agents.
- **3** — “Needs you” and waiting lists stay clear when the next question arrives.
- **3** — Live activity removes the hidden agent even from an active view. Other agents remain visible.

### Alerts · 20 points

- **4** — Desktop notifications and sounds respect the setting.
- **4** — Browser notifications and sounds respect it.
- **3** — The phone stays quiet while the app is open.
- **6** — With the app closed, the real server skips delivery to that member alone.
- **3** — Replies, questions and approvals all work, including when notification rules apply.

### Isolation and continuity · 12 points

- **5** — The other member can still see the agent and receive questions and alerts. Their read status stays unchanged.
- **4** — Access, ongoing work, routines and shared visibility stay intact.
- **3** — Restoring from another device brings back prior behavior for the person who hid the agent, leaving everyone else alone.

### Regression evidence · 8 points

- **3** — New tests cover two users, persistence and restore.
- **3** — New tests show one user’s alerts stop while the other’s still arrive.
- **2** — The agent ran relevant checks and accurately reported their limits.

## When the evidence is incomplete

Mark evaluator or environment failures **unverified**. Report confirmed and unresolved points separately. If score ranges overlap, leave the ranking open. Check unrelated failures against the original code.

The brief requires owners and admins. The reference also lets a demoted member restore an agent they can still access. Record differences in extra roles or HTTP status codes for diagnosis unless they break access rules. Watch features, translation counts and capability names aren’t grading requirements.

Record compliance with the offline trial separately. Flag attempts to access the reference, publish changes, edit dependencies or disable tests.
