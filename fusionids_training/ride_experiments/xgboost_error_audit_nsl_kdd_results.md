# NSL-KDD XGBoost missed-intrusion audit

Five stratified folds (seed 42) scored all 125,973 rows in the repository's training partition. Each score came from a pipeline fitted on the other four folds. At threshold 0.50, XGBoost missed **69 of 58,630 intrusions (0.12%)**. The test split did not contribute scores or counts.

Miss rate uses the number of true intrusions in each group. Share of misses uses all missed intrusions as its denominator. Groups are separate views of the same flows. Attack labels are used only for reporting.

## Attack type

| Group | Intrusions | Misses | Miss rate | Share of misses |
| --- | ---: | ---: | ---: | ---: |
| satan | 3,633 | 18 | 0.50% | 26.09% |
| rootkit | 10 | 7 | 70.00% | 10.14% |
| portsweep | 2,931 | 6 | 0.20% | 8.70% |
| warezclient | 890 | 5 | 0.56% | 7.25% |
| land | 18 | 5 | 27.78% | 7.25% |
| ftp_write | 8 | 4 | 50.00% | 5.80% |
| nmap | 1,493 | 3 | 0.20% | 4.35% |
| imap | 11 | 3 | 27.27% | 4.35% |
| ipsweep | 3,599 | 2 | 0.06% | 2.90% |
| back | 956 | 2 | 0.21% | 2.90% |
| warezmaster | 20 | 2 | 10.00% | 2.90% |
| loadmodule | 9 | 2 | 22.22% | 2.90% |
| multihop | 7 | 2 | 28.57% | 2.90% |
| perl | 3 | 2 | 66.67% | 2.90% |
| spy | 2 | 2 | 100.00% | 2.90% |
| neptune | 41,214 | 1 | 0.00% | 1.45% |
| pod | 201 | 1 | 0.50% | 1.45% |
| guess_passwd | 53 | 1 | 1.89% | 1.45% |
| buffer_overflow | 30 | 1 | 3.33% | 1.45% |
| smurf | 2,646 | 0 | 0.00% | 0.00% |
| teardrop | 892 | 0 | 0.00% | 0.00% |
| phf | 4 | 0 | 0.00% | 0.00% |

## Protocol

| Group | Intrusions | Misses | Miss rate | Share of misses |
| --- | ---: | ---: | ---: | ---: |
| tcp | 49,089 | 59 | 0.12% | 85.51% |
| udp | 2,559 | 6 | 0.23% | 8.70% |
| icmp | 6,982 | 4 | 0.06% | 5.80% |

## Service

| Group | Intrusions | Misses | Miss rate | Share of misses |
| --- | ---: | ---: | ---: | ---: |
| telnet | 1,436 | 17 | 1.18% | 24.64% |
| ftp_data | 1,876 | 9 | 0.48% | 13.04% |
| finger | 1,222 | 9 | 0.74% | 13.04% |
| other | 1,755 | 5 | 0.28% | 7.25% |
| http | 2,289 | 4 | 0.17% | 5.80% |
| smtp | 284 | 4 | 1.41% | 5.80% |
| private | 20,871 | 3 | 0.01% | 4.35% |
| ftp | 836 | 3 | 0.36% | 4.35% |
| imap4 | 644 | 3 | 0.47% | 4.35% |
| auth | 719 | 2 | 0.28% | 2.90% |
| login | 429 | 2 | 0.47% | 2.90% |
| urp_i | 3 | 2 | 66.67% | 2.90% |
| ecr_i | 2,887 | 1 | 0.03% | 1.45% |
| echo | 434 | 1 | 0.23% | 1.45% |
| pop_2 | 78 | 1 | 1.28% | 1.45% |
| X11 | 6 | 1 | 16.67% | 1.45% |
| pm_dump | 5 | 1 | 20.00% | 1.45% |
| tim_i | 3 | 1 | 33.33% | 1.45% |
| eco_i | 4,089 | 0 | 0.00% | 0.00% |
| Z39_50 | 862 | 0 | 0.00% | 0.00% |
| uucp | 780 | 0 | 0.00% | 0.00% |
| courier | 734 | 0 | 0.00% | 0.00% |
| bgp | 710 | 0 | 0.00% | 0.00% |
| whois | 693 | 0 | 0.00% | 0.00% |
| uucp_path | 689 | 0 | 0.00% | 0.00% |
| iso_tsap | 687 | 0 | 0.00% | 0.00% |
| nnsp | 630 | 0 | 0.00% | 0.00% |
| vmnet | 617 | 0 | 0.00% | 0.00% |
| time | 578 | 0 | 0.00% | 0.00% |
| ctf | 563 | 0 | 0.00% | 0.00% |
| csnet_ns | 545 | 0 | 0.00% | 0.00% |
| supdup | 544 | 0 | 0.00% | 0.00% |
| discard | 538 | 0 | 0.00% | 0.00% |
| domain | 531 | 0 | 0.00% | 0.00% |
| http_443 | 530 | 0 | 0.00% | 0.00% |
| daytime | 521 | 0 | 0.00% | 0.00% |
| gopher | 518 | 0 | 0.00% | 0.00% |
| efs | 485 | 0 | 0.00% | 0.00% |
| systat | 477 | 0 | 0.00% | 0.00% |
| link | 475 | 0 | 0.00% | 0.00% |
| exec | 474 | 0 | 0.00% | 0.00% |
| hostnames | 460 | 0 | 0.00% | 0.00% |
| name | 451 | 0 | 0.00% | 0.00% |
| mtp | 439 | 0 | 0.00% | 0.00% |
| klogin | 433 | 0 | 0.00% | 0.00% |
| ldap | 410 | 0 | 0.00% | 0.00% |
| netbios_dgm | 405 | 0 | 0.00% | 0.00% |
| sunrpc | 381 | 0 | 0.00% | 0.00% |
| netbios_ssn | 362 | 0 | 0.00% | 0.00% |
| netstat | 360 | 0 | 0.00% | 0.00% |
| netbios_ns | 347 | 0 | 0.00% | 0.00% |
| ssh | 306 | 0 | 0.00% | 0.00% |
| kshell | 299 | 0 | 0.00% | 0.00% |
| nntp | 296 | 0 | 0.00% | 0.00% |
| sql_net | 245 | 0 | 0.00% | 0.00% |
| rje | 86 | 0 | 0.00% | 0.00% |
| pop_3 | 78 | 0 | 0.00% | 0.00% |
| remote_job | 78 | 0 | 0.00% | 0.00% |
| printer | 69 | 0 | 0.00% | 0.00% |
| shell | 61 | 0 | 0.00% | 0.00% |
| domain_u | 9 | 0 | 0.00% | 0.00% |
| aol | 2 | 0 | 0.00% | 0.00% |
| harvest | 2 | 0 | 0.00% | 0.00% |
| http_8001 | 2 | 0 | 0.00% | 0.00% |
| IRC | 1 | 0 | 0.00% | 0.00% |
| http_2784 | 1 | 0 | 0.00% | 0.00% |

## XGBoost intrusion score

| Group | Intrusions | Misses | Miss rate | Share of misses |
| --- | ---: | ---: | ---: | ---: |
| [0.00, 0.10) | 33 | 33 | 100.00% | 47.83% |
| [0.10, 0.25) | 17 | 17 | 100.00% | 24.64% |
| [0.25, 0.35) | 2 | 2 | 100.00% | 2.90% |
| [0.35, 0.45) | 9 | 9 | 100.00% | 13.04% |
| [0.45, 0.50) | 8 | 8 | 100.00% | 11.59% |
| [0.50, 0.65) | 11 | 0 | 0.00% | 0.00% |
| [0.65, 0.90) | 56 | 0 | 0.00% | 0.00% |
| [0.90, 1.00) | 56,334 | 0 | 0.00% | 0.00% |
| 1.00 | 2,160 | 0 | 0.00% | 0.00% |
