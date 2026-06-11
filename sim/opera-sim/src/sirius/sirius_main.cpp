// sirius_main.cpp -- Sirius (SIGCOMM'20) stand-in built on the Opera htsim
// fork's event engine (eventlist.h / simtime_picosec).
//
// Model (Sirius Sec. 7, flat-network simplification, see DEVIATIONS.md):
//  - N end hosts, each with one R-Gbps uplink into the optical rotor fabric.
//  - Time is divided into fixed slots (default 100 ns). In slot t, host i is
//    connected one-to-one to peer(i,t) = (i + 1 + (t mod (N-1))) mod N --
//    the cyclic AWGR/grating schedule; every ordered pair meets once per
//    N-1 slots.
//  - One fixed-size cell per slot per host (cell = R * slot / 8 bytes).
//  - Per-destination VOQ of depth Q (default 4) refilled from a per-dest
//    FIFO flow backlog; direct single-hop delivery, no in-network buffering,
//    no drops.
//  - FCT = (time last cell finishes arriving) - (flow arrival time).
//
// Input trace: CSV lines "flow_id,src,dst,size_bytes,start_time_sec"
// (same converter output as for the Shale simulator).
// Output: <out>/fct.csv lines "flow_id,num_cells,duration_ns,start_ns"
//         <out>/stats   goodput summary.

#include "eventlist.h"
#include <algorithm>
#include <cassert>
#include <map>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

struct FlowRec {
   int64_t id;
   int32_t src, dst;
   int64_t bytes;
   int64_t start_ns;
   int64_t cells;
   int64_t remaining;   // cells not yet queued into VOQ
   int64_t unacked;     // cells not yet delivered
};

struct VOQ {
   std::deque<int32_t> cells;        // flow index of each queued cell
   std::deque<int32_t> backlog;      // flow indices with remaining>0, FIFO
};

class SiriusRotor : public EventSource {
 public:
   SiriusRotor(EventList& ev, int n, simtime_picosec slot_ps,
               simtime_picosec prop_ps, int voq_depth,
               std::vector<FlowRec>& flows, std::ofstream& fct,
               int64_t max_slots)
       : EventSource(ev, "sirius_rotor"), N(n), SLOT(slot_ps), PROP(prop_ps),
         QDEPTH(voq_depth), flows_(flows), fct_(fct), max_slots_(max_slots) {
      voq_.assign((size_t)N * N, VOQ());  // [src*N + dst]; backlog kept in dst entry
      vq_count_.assign(N, 0);
      next_flow_ = 0;
      slot_ = 0;
      completed_ = 0;
      cells_delivered_ = 0;
      eventlist().sourceIsPending(*this, 0);
   }

   void doNextEvent() override {
      simtime_picosec now = eventlist().now();
      // admit newly arrived flows
      while (next_flow_ < flows_.size() &&
             (simtime_picosec)flows_[next_flow_].start_ns * 1000ULL <= now) {
         FlowRec& f = flows_[next_flow_];
         VOQ& q = voq_[(size_t)f.src * N + f.dst];
         q.backlog.push_back((int32_t)next_flow_);
         refill(f.src, f.dst);
         active_[f.src] = true;
         next_flow_++;
      }
      // serve: in slot t, src i -> peer
      int64_t shift = 1 + (slot_ % (N - 1));
      for (auto it = active_.begin(); it != active_.end();) {
         int i = it->first;
         if (vq_count_[i] == 0) { it = active_.erase(it); continue; }
         int p = (int)((i + shift) % N);
         VOQ& q = voq_[(size_t)i * N + p];
         if (!q.cells.empty()) {
            int32_t fi = q.cells.front();
            q.cells.pop_front();
            vq_count_[i]--;
            refill(i, p);
            FlowRec& f = flows_[fi];
            f.unacked--;
            cells_delivered_++;
            if (f.unacked == 0) {
               // cell occupies this slot on the wire, then propagates
               int64_t done_ns = (int64_t)((now + SLOT + PROP) / 1000ULL);
               fct_ << f.id << "," << f.cells << ","
                    << (done_ns - f.start_ns) << "," << f.start_ns << "\n";
               completed_++;
            }
         }
         ++it;
      }
      slot_++;
      bool work_left = next_flow_ < flows_.size() || !active_.empty();
      if ((max_slots_ == 0 || slot_ < max_slots_) &&
          (work_left || next_flow_ < flows_.size()))
         eventlist().sourceIsPendingRel(*this, SLOT);
      else
         finished_at_ = now;
   }

   void refill(int src, int dst) {
      VOQ& q = voq_[(size_t)src * N + dst];
      while ((int)q.cells.size() < QDEPTH && !q.backlog.empty()) {
         int32_t fi = q.backlog.front();
         FlowRec& f = flows_[fi];
         q.cells.push_back(fi);
         vq_count_[src]++;
         f.remaining--;
         if (f.remaining == 0) q.backlog.pop_front();
      }
   }

   int N; simtime_picosec SLOT, PROP; int QDEPTH;
   std::vector<FlowRec>& flows_;
   std::ofstream& fct_;
   int64_t max_slots_, slot_;
   std::vector<VOQ> voq_;
   std::vector<int> vq_count_;
   std::map<int,bool> active_;
   size_t next_flow_;
   int64_t completed_, cells_delivered_;
   simtime_picosec finished_at_ = 0;
};

static const char* getopt_val(int argc, char** argv, const char* name, const char* dflt) {
   for (int i = 1; i + 1 < argc; i++)
      if (!strcmp(argv[i], name)) return argv[i + 1];
   return dflt;
}

int main(int argc, char** argv) {
   if (argc < 2 || !strcmp(argv[1], "--help")) {
      std::cerr << "usage: htsim_sirius --trace f.csv --out dir [--nodes N]\n"
                   "  [--slot-ns 100] [--prop-ns 500] [--rate-gbps 50]\n"
                   "  [--voq 4] [--max-slots 0] [--max-flows-read 0]\n";
      return argc < 2;
   }
   std::string trace = getopt_val(argc, argv, "--trace", "");
   std::string out = getopt_val(argc, argv, "--out", "sirius-out");
   int N = atoi(getopt_val(argc, argv, "--nodes", "256"));
   double slot_ns = atof(getopt_val(argc, argv, "--slot-ns", "100"));
   double prop_ns = atof(getopt_val(argc, argv, "--prop-ns", "500"));
   double rate_gbps = atof(getopt_val(argc, argv, "--rate-gbps", "50"));
   int voq = atoi(getopt_val(argc, argv, "--voq", "4"));
   int64_t max_slots = atoll(getopt_val(argc, argv, "--max-slots", "0"));
   int64_t max_read = atoll(getopt_val(argc, argv, "--max-flows-read", "0"));

   int64_t cell_bytes = (int64_t)(rate_gbps * slot_ns / 8.0);  // payload per slot
   std::cerr << "sirius: N=" << N << " slot=" << slot_ns << "ns cell="
             << cell_bytes << "B voq=" << voq << " prop=" << prop_ns << "ns\n";

   std::ifstream tf(trace);
   if (!tf) { std::cerr << "cannot open trace " << trace << "\n"; return 1; }
   std::vector<FlowRec> flows;
   std::string line;
   while (std::getline(tf, line)) {
      if (line.empty()) continue;
      FlowRec f{};
      double start_sec;
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream ss(line);
      ss >> f.id >> f.src >> f.dst >> f.bytes >> start_sec;
      f.start_ns = (int64_t)(start_sec * 1e9 + 0.5);
      f.cells = (f.bytes + cell_bytes - 1) / cell_bytes;
      f.remaining = f.unacked = f.cells;
      if (f.src >= N || f.dst >= N) { std::cerr << "node id out of range\n"; return 1; }
      flows.push_back(f);
      if (max_read && (int64_t)flows.size() >= max_read) break;
   }
   std::sort(flows.begin(), flows.end(),
             [](const FlowRec& a, const FlowRec& b) { return a.start_ns < b.start_ns; });

   system(("mkdir -p " + out).c_str());
   std::ofstream fct(out + "/fct.csv");

   EventList ev;
   SiriusRotor rotor(ev, N, (simtime_picosec)(slot_ns * 1000),
                     (simtime_picosec)(prop_ns * 1000), voq, flows, fct, max_slots);
   while (ev.doNextEvent()) {}

   std::ofstream stats(out + "/stats");
   double dur_s = ev.now() / 1e12;
   stats << "completed_flows " << rotor.completed_ << "\n"
         << "total_flows " << flows.size() << "\n"
         << "cells_delivered " << rotor.cells_delivered_ << "\n"
         << "sim_seconds " << dur_s << "\n"
         << "goodput_norm "
         << (double)rotor.cells_delivered_ * cell_bytes * 8.0 / (dur_s * N * rate_gbps * 1e9)
         << "\n";
   // incomplete flows for censoring report
   std::ofstream inc(out + "/incomplete-flows.csv");
   for (auto& f : flows)
      if (f.unacked > 0)
         inc << f.id << "," << f.cells << "," << f.unacked << "," << f.start_ns << "\n";
   std::cerr << "done: " << rotor.completed_ << "/" << flows.size() << " flows\n";
   return 0;
}
