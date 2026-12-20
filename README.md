# Coding on a single Radeon RX 9070 XT

How far can you get with a coding model running on a 16 GB graphics card and 32 GB of RAM? We tried small Python fixes, long log searches and a feature that had to work across a server, desktop, browser and phone.

[Choose a setup](GUIDE.md) · [Read the Openbot results](openbot-eval/README.md) · [Browse the benchmarks](BENCHMARKS.md)

## What is the Openbot test?

[Openbot](https://github.com/openbot-hub/openbot) is an app for working with several AI agents in one place. A family can share a server, with each person chatting to their own agents. If you manage that server, you might need to change someone else’s agent settings without seeing their chat previews or getting their notifications.

That’s the idea behind [“Hide for me”](https://github.com/openbot-hub/openbot/issues/11831#issuecomment-7849948145). At the version we tested, hiding an agent changed the list for everyone. Muting it left the chat in your list.

We turned that feature request into a coding test. We ran Qwen4, Glimmer and Inkling in **five different setups**. Each started from the same copy of Openbot and got one uninterrupted attempt to implement the feature and run tests. Then we checked the patches ourselves.

Four patches picked the right people to notify in every server test. **None got the whole feature right.** Even Qwen4 on Radiance, which tied for the highest score, could leave a chat pinned and show the alerts you wanted to silence.

## Which model would we use?

| If you want to… | We’d start with | What happened here |
|---|---|---|
| Hand off a feature across several apps | [Qwen4 on Radiance, high effort](openbot-eval/README.md#what-broke) | It tied Inkling at 72.5/100 and finished in 23m 42s. Inkling took 62m 16s. |
| Get a first patch back quickly | [Local Glimmer 1.5 30B](GUIDE.md#how-to-run-a-guided-retry) | It finished first in 16m 12s and scored 64.5/100. The desktop and server disagreed about what was hidden. |
| Refine a function in chat | [Inkling 2 Mini on Nib](openbot-eval/DIALOGUE.md) | With reasoning effort set to `none`, it passed all three rounds in 4.63 seconds total. |
| Fix a small bug with good tests | [Qwen4 on Vulkan, thinking off](GUIDE.md#why-we-sometimes-turn-thinking-off) | It fixed two repositories in 27.63 seconds. Inkling at low effort took 30.08 seconds. Both passed all 40 checks. |

**When would we turn thinking off?** For a narrow fix with a failing test and a clear expected result. On the two repairs, Qwen4 direct passed the same checks as high effort in less than half the time. On a separate chat task it missed half the first round’s cases. [See the tradeoff and when we’d choose Inkling or Glimmer](GUIDE.md#why-we-sometimes-turn-thinking-off).

Radiance and Nib are the programs that run the models. Changing the program can also mean changing how the model is compressed and how it generates text. Four Openbot runs used this PC. The fifth used a hosted model for comparison. We haven’t timed how long a reviewer would need to get each patch ready to merge.

## Why throughput can mislead

Qwen4 on Radiance wrote **103 tokens per second** across the whole job. Glimmer managed 46 and still finished seven and a half minutes earlier. The difference was how much each generated. Glimmer used 44,578 tokens, including reasoning. Qwen4 used 146,540.

Even summarizing a long conversation takes time. Inkling spent nearly 14 minutes on summaries alone. For a coding task, we’d look at [time to a patch and what still needs fixing](GUIDE.md) first.

## Can you paste an entire log into the chat?

We hid three labels in a build log. [Qwen4 on Radiance](BENCHMARKS.md#qwen4-on-radiance) found all three at 300,078 tokens and two at 400,090. It wrapped every long answer in Markdown, so a strict JSON parser rejected all three responses.

For exact IDs, try a lookup tool. In a [separate Glimmer test](BENCHMARKS.md#read-only-lookup-control), the client fetched just the requested rows. Glimmer got every label right, even with nearly half a million tokens in the original log.

## Test system and methods

We used a Radeon RX 9070 XT with 16 GB of video memory, a Ryzen 5 7600X and 32 GB of DDR5-6000 memory (two 16 GB sticks). We ran one GPU workload at a time on Ubuntu 26.04.1 with Mesa RADV 26.2.4 and HIP builds for gfx1201. Some builds included experimental changes.

[oh-my-pi 19.8.4](results/omp-release.tsv) gave each agent tools to read, edit and test code in isolation. A separate grader checked the submitted changes. The [Openbot rubric](openbot-eval/RUBRIC.md) explains how a patch can earn points and still fail the user’s task.

## Explore the measurements

- **Set up a model** with the [request examples](SAMPLING.md), [model checksums](results/models.txt) and [engine versions](results/engines.tsv).
- **Compare workloads** in the [benchmark notebook](BENCHMARKS.md), [small repairs](openbot-eval/REPAIRS.md) and [long tool sessions](BENCHMARKS.md#agent-sessions).
- **Investigate memory and speed** in the [Strata memory tests](STRATA-NEMO.md) and [Inkling and Mistral experiments](openbot-eval/SPEED.md#maya-s-on-hip).
- **Check the numbers** in the [126 benchmark records](results/overview.csv), [Openbot runs](openbot-eval/runs.csv) and [requests by prompt size](openbot-eval/depth.csv).

Run `python3 verify.py` with Python 3.10 or newer to check the tables and local links. It uses only the standard library.

These results cover December 2026. The public files include measurements and settings. Repeating the runs requires a separate inference setup. We keep raw conversations, generated patches, credentials, host configuration and internal launchers private.
