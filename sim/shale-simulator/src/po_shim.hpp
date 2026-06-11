// po_shim.hpp -- minimal drop-in replacement for the subset of
// boost::program_options, boost::iostreams (tee), and boost::lexical_cast
// used by the Shale simulator. Added so the simulator builds without boost.
// SIMULATION LOGIC IS UNTOUCHED; this only replaces CLI parsing and logging plumbing.
#pragma once
#include <any>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace boost {

template <class T, class S>
T lexical_cast(const S& s) {
   std::ostringstream os; os << s;
   if constexpr (std::is_same_v<T, std::string>) return os.str();
   else { T out{}; std::istringstream is(os.str()); is >> out; return out; }
}

namespace iostreams {
template <class S1, class S2>
struct tee_device { S1& s1; S2& s2; tee_device(S1& a, S2& b) : s1(a), s2(b) {} };

template <class TD>
class stream : public std::ostream {
   struct tbuf : std::streambuf {
      std::streambuf *b1 = nullptr, *b2 = nullptr;
      int overflow(int c) override {
         if (c != EOF) { b1->sputc((char)c); b2->sputc((char)c); }
         return c;
      }
      int sync() override { b1->pubsync(); b2->pubsync(); return 0; }
   } buf_;
 public:
   explicit stream(TD& td) : std::ostream(nullptr) {
      buf_.b1 = td.s1.rdbuf(); buf_.b2 = td.s2.rdbuf();
      rdbuf(&buf_);
   }
};
}  // namespace iostreams

namespace program_options {

struct value_semantic {
   virtual ~value_semantic() = default;
   virtual bool needs_arg() const { return true; }
   virtual void parse(const std::string& text) = 0;
   virtual bool has_value() const = 0;   // default present or explicitly set
   virtual std::any get() const = 0;
};

template <class T>
struct typed_value : value_semantic {
   T val{}; bool has_def = false; bool was_set = false;
   typed_value* default_value(const T& v) { val = v; has_def = true; return this; }
   void parse(const std::string& s) override {
      std::istringstream is(s); is >> val;
      if (is.fail()) { std::cerr << "Error: bad value '" << s << "'" << std::endl; exit(1); }
      was_set = true;
   }
   bool has_value() const override { return has_def || was_set; }
   std::any get() const override { return val; }
};
template <class T> typed_value<T>* value() { return new typed_value<T>(); }

struct bool_switch_t : value_semantic {
   bool* target; bool was_set = false;
   explicit bool_switch_t(bool* t) : target(t) { if (target) *target = false; }
   bool_switch_t* default_value(bool v) { if (target) *target = v; return this; }
   bool needs_arg() const override { return false; }
   void parse(const std::string&) override { if (target) *target = true; was_set = true; }
   bool has_value() const override { return was_set; }
   std::any get() const override { return target ? *target : false; }
};
inline bool_switch_t* bool_switch(bool* t) { return new bool_switch_t(t); }

struct option_info {
   std::string long_name, short_name, desc;
   std::shared_ptr<value_semantic> sem;  // null => plain flag (e.g. --help)
   bool seen = false;
};

class options_description;

class options_adder {
   options_description* od;
 public:
   explicit options_adder(options_description* d) : od(d) {}
   options_adder& operator()(const char* spec, const char* desc);
   options_adder& operator()(const char* spec, value_semantic* sem, const char* desc);
};

class options_description {
 public:
   std::string caption;
   std::vector<option_info> opts;
   explicit options_description(const std::string& c) : caption(c) {}
   options_adder add_options() { return options_adder(this); }
   option_info* find(const std::string& name, bool is_short) {
      for (auto& o : opts)
         if ((is_short ? o.short_name : o.long_name) == name) return &o;
      return nullptr;
   }
};

inline options_adder& options_adder::operator()(const char* spec, const char* desc) {
   option_info oi; std::string s(spec);
   auto comma = s.find(',');
   oi.long_name = s.substr(0, comma);
   if (comma != std::string::npos) oi.short_name = s.substr(comma + 1);
   oi.desc = desc;
   od->opts.push_back(std::move(oi));
   return *this;
}
inline options_adder& options_adder::operator()(const char* spec, value_semantic* sem, const char* desc) {
   (*this)(spec, desc);
   od->opts.back().sem.reset(sem);
   return *this;
}

inline std::ostream& operator<<(std::ostream& os, const options_description& od) {
   os << od.caption << ":\n";
   for (auto& o : od.opts) {
      os << "  --" << o.long_name;
      if (!o.short_name.empty()) os << " [ -" << o.short_name << " ]";
      if (o.sem && o.sem->needs_arg()) os << " arg";
      os << "\n        " << o.desc << "\n";
   }
   return os;
}

struct variable_value {
   std::any v;
   template <class T> T as() const { return std::any_cast<T>(v); }
};

class variables_map {
 public:
   std::map<std::string, variable_value> values;
   size_t count(const std::string& name) const { return values.count(name); }
   const variable_value& operator[](const std::string& name) const {
      auto it = values.find(name);
      if (it == values.end()) { std::cerr << "Error: missing option " << name << std::endl; exit(1); }
      return it->second;
   }
};

inline variables_map parse_command_line(int argc, const char* const* argv, options_description& desc) {
   // mark flags seen
   for (int i = 1; i < argc; i++) {
      std::string tok = argv[i];
      option_info* oi = nullptr;
      std::string inline_val; bool has_inline = false;
      if (tok.rfind("--", 0) == 0) {
         std::string body = tok.substr(2);
         auto eq = body.find('=');
         if (eq != std::string::npos) { inline_val = body.substr(eq + 1); has_inline = true; body = body.substr(0, eq); }
         oi = desc.find(body, false);
      } else if (tok.size() >= 2 && tok[0] == '-' && !isdigit(tok[1]) && tok[1] != '.') {
         oi = desc.find(tok.substr(1, 1), true);
         if (oi && tok.size() > 2) { inline_val = tok.substr(2); has_inline = true; }
      } else {
         std::cerr << "Error: unexpected token '" << tok << "'" << std::endl; exit(1);
      }
      if (!oi) { std::cerr << "Error: unknown option '" << tok << "'" << std::endl; exit(1); }
      oi->seen = true;
      if (oi->sem && oi->sem->needs_arg()) {
         std::string val;
         if (has_inline) val = inline_val;
         else if (i + 1 < argc) val = argv[++i];
         else { std::cerr << "Error: option '" << tok << "' requires a value" << std::endl; exit(1); }
         oi->sem->parse(val);
      } else if (oi->sem) {
         oi->sem->parse("");
      }
   }
   variables_map vm;
   for (auto& o : desc.opts) {
      if (o.sem && o.sem->has_value()) vm.values[o.long_name] = variable_value{o.sem->get()};
      else if (!o.sem && o.seen) vm.values[o.long_name] = variable_value{true};
   }
   return vm;
}

inline void store(const variables_map& src, variables_map& dst) { dst = src; }
inline void notify(variables_map&) {}

}  // namespace program_options
}  // namespace boost
