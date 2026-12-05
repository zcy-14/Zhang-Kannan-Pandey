Reproducing nPrint for Application Identification on the netML VPN-nonVPN Dataset (Zhang, Kannan, Pandey)


Specific feedback for us:
Good. Running the paper's random split and then a stricter session-level split to see whether accuracy is inflated is the most useful experiment anyone proposed on this dataset, because it tests the published number itself. Clear division of labor.
Make the random-versus-session split comparison the headline, at all three granularities. If the gap is large, that is a finding about the benchmark; if it is small, that is reassuring and also worth reporting.
AutoGluon at three granularities is three heavy runs. Do the 7-class one first and time-box the others; the random forest is the model that runs everywhere.




General note on slack: A few things that came up over and over, so I'll just say them once here.
• Three things I saw in a lot of proposals: (1) split your data by sample/session/capture, not by packet, and say how you split it; (2) if you're working on a benchmark dataset, report the metric the benchmark uses (balanced accuracy, macro-F1, whatever it is) next to the published number, because plain accuracy on unbalanced classes isn't comparable; (3) IP addresses and ports are a leak on these captures, not a feature. The model learns the server, not the application.
• Four weeks goes fast. In each note I've suggested what I think the deliverable should be. If you look at it and think "no way," reply on the issue and we'll figure out what to cut. I would much rather see a small thing done well than a big thing half done. (That's also how it gets graded.)
• A bunch of you are working on the same dataset, or on closely related questions. The notes say who. Go talk to each other. Share the data loader, agree on a split, compare numbers. This isn't a competition, and two teams getting the same answer is a better result than one.
• Related: unless anyone objects, I'd like to post the list of project titles and team members to the channel, so you can see who's working on what and find the people you should be talking to. Honestly I also just think you'll be psyched to see what everyone else is doing. If you'd rather not be on that list, DM me by tonight.
• Do a lit review. This is easy now, and it's the fastest way to figure out where your question sits relative to what's already been done. A paragraph of related work with a handful of citations in the final report is fine. Research track teams especially, but really everyone.
• Compute: we don't have any to give out, sorry. Plan for a laptop plus Colab. The university may have some grants for student compute, and if your project really needs more, let me know and I'll help you look.
• You don't need to resubmit the proposal. But I'm happy to look at any tweaks to your plan over the next week or at office hours.


we're pretty sure only the 1st bullet point applies to our case