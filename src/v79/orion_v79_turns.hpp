// CG-V79: several runs with PLUMED on one card take turns (ORION). Host code only, no CUDA in here.
//
// A step with PLUMED waits for the card, so with several processes the card changes from one to the other in every step, and that costs more than the step itself: with the lab's box of
// 117,495 beads (RTX 4000 Ada) one run made 18,181 ns/day, four runs 8,350 together. So these runs have the card in turns of 50 ms, and together they are nearly as fast as one.
//
// Who has the turn has a listening socket whose name is made of the user and the card. There is no file: the kernel frees the name when the process ends, however it ends. Who finds the name
// taken connects to it and waits, and the kernel keeps the order. At the end of its turn a run gives the socket itself to the first one that waits, and queues up again behind all others.
//
// Turns decide when the steps run, never what they compute. So whatever goes wrong here isn't an error of the run: it goes on without a turn, as if there were none.
//
//   GMX5X_TURNS=0     no turns
//   GMX5X_TURNS=NAME  turns with all runs of this user that have the same name, for tests
#ifndef GMX5X_ORION_V79_TURNS_HPP
#define GMX5X_ORION_V79_TURNS_HPP

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

namespace gmx5x
{
namespace v79
{

class Turns // one for the whole process, also if it has several loops
{
public:
    using Clock = std::chrono::steady_clock;
    using Time  = Clock::duration;

    // Without a name there are no turns. patience: so long a run waits for its turn. Then something is wrong with the run that has it, and it goes on without one for a while.
    explicit Turns(const std::string& name = {}, Time turn = std::chrono::milliseconds(50), Time patience = std::chrono::seconds(2)) : turn_(turn), patience_(patience), pause_(patience)
    {
        const std::string whole = "gmx5x-turns-" + std::to_string(geteuid()) + "-" + name;
        if (name.empty() || whole.size() + 1 > sizeof address_.sun_path) return;
        address_.sun_family = AF_UNIX; // sun_path[0] stays 0: a name that is no file
        std::memcpy(address_.sun_path + 1, whole.data(), whole.size());
        length_ = socklen_t(offsetof(sockaddr_un, sun_path) + 1 + whole.size());
    }
    Turns(const Turns&) = delete;
    Turns& operator=(const Turns&) = delete;
    ~Turns() { shut(listen_); }

    bool    mine() const { return listen_ >= 0; }
    int64_t got() const { return got_; }   // from another run, so far
    double  waited() const { return std::chrono::duration<double>(waited_).count(); } // s

    // In front of a step: waits for the turn, if others have it. Does nothing while it is ours.
    void take()
    {
        if (mine() || !length_ || hostTime_ > kMostHostTime) return;
        const Clock::time_point from = Clock::now(), last = from + patience_;
        if (from < again_) return;
        for (bool waited = false;;)
        {
            const int s = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
            if (s < 0) return void(length_ = 0);
            const sockaddr* const name = reinterpret_cast<const sockaddr*>(&address_);
            if (bind(s, name, length_) == 0) // nobody has it
            {
                if (listen(s, 128) != 0) return shutBoth(s);
                return begin(s, from, waited);
            }
            if (errno != EADDRINUSE) return shutBoth(s);
            if (connect(s, name, length_) == 0)
            {
                if (!ourUser(s)) return shutBoth(s);
                const int given = wait(s, last);
                close(s);
                waited = true;
                if (given >= 0) return begin(given, from, true);
            }
            else // the one who has the name doesn't listen yet, or the queue is full
            {
                close(s);
                const timespec moment{ 0, 100000 };
                nanosleep(&moment, nullptr);
            }
            const Clock::time_point now = Clock::now();
            if (now < last) continue; // the run that had the turn has ended: whoever is first has the next one
            waited_ += now - from;
            again_ = now + pause_;
            pause_ = std::min(2 * pause_, 64 * patience_);
            return;
        }
    }
    // After a step: is the turn over, and does somebody wait? leaving: the run is about to do something without the card.
    bool over(bool leaving = false)
    {
        if (!mine()) return false;
        const Clock::time_point now = Clock::now();
        if (now - since_ < (leaving ? turn_ / 2 : turn_)) return false; // a short break is cheaper than two changes
        if (somebodyWaits()) return true;
        since_ = now - turn_ + turn_ / 16; // asks again a little later
        return false;
    }
    // The run does something without the card now: whoever comes needn't wait for it
    void leave()
    {
        if (mine() && !somebodyWaits()) shut(listen_);
    }
    // Gives the turn to the first one that waits. The card has to be done with everything that this run has launched.
    void pass()
    {
        while (mine())
        {
            const int to = accept4(listen_, nullptr, nullptr, SOCK_CLOEXEC);
            if (to < 0 && errno == EINTR) continue;
            if (to < 0) return void(since_ = Clock::now()); // nobody any more: it stays ours
            const bool given = ourUser(to) && give(to, listen_);
            close(to);
            if (given) shut(listen_);
        }
    }
    // What PLUMED needs on the CPU in a step. With much of it the card would wait for the CPU through the whole turn, and changes in every step are cheaper than that.
    void hostTime(Time t)
    {
        hostTime_ += (std::min(t, 4 * kMostHostTime) - hostTime_) / 64;
        if (hostTime_ > kMostHostTime) shut(listen_); // those who wait find out at once
    }

private:
    static constexpr Time kMostHostTime = std::chrono::microseconds(150);

    bool somebodyWaits() const
    {
        pollfd p{ listen_, POLLIN, 0 };
        return poll(&p, 1, 0) > 0;
    }

    void begin(int s, Clock::time_point from, bool waited)
    {
        listen_ = s, since_ = Clock::now(), pause_ = patience_;
        if (waited) ++got_, waited_ += since_ - from;
    }
    static void shut(int& s)
    {
        if (s >= 0) close(s);
        s = -1;
    }
    void shutBoth(int s) { close(s), length_ = 0; } // such sockets don't work here: no turns in this run
    static bool ourUser(int s)
    {
        ucred     other{};
        socklen_t n = sizeof other;
        return getsockopt(s, SOL_SOCKET, SO_PEERCRED, &other, &n) == 0 && other.uid == geteuid();
    }
    union Parcel // a file descriptor on its way
    {
        cmsghdr head;
        char    room[CMSG_SPACE(sizeof(int))];
    };
    static bool give(int to, int what)
    {
        char   byte = 1;
        iovec  data{ &byte, 1 };
        Parcel parcel{};
        msghdr m{};
        m.msg_iov = &data, m.msg_iovlen = 1, m.msg_control = &parcel, m.msg_controllen = sizeof parcel;
        cmsghdr* const c = CMSG_FIRSTHDR(&m);
        c->cmsg_level = SOL_SOCKET, c->cmsg_type = SCM_RIGHTS, c->cmsg_len = CMSG_LEN(sizeof what);
        std::memcpy(CMSG_DATA(c), &what, sizeof what);
        return sendmsg(to, &m, MSG_NOSIGNAL) == 1;
    }
    // The socket of the turn, or -1: the other side has gone, or the time is up
    static int wait(int s, Clock::time_point last)
    {
        for (;;)
        {
            const int64_t left = std::chrono::duration_cast<std::chrono::milliseconds>(last - Clock::now()).count();
            pollfd        p{ s, POLLIN, 0 };
            const int     n = poll(&p, 1, int(std::max<int64_t>(left, 0)));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -1;
            char   byte = 0;
            iovec  data{ &byte, 1 };
            Parcel parcel{};
            msghdr m{};
            m.msg_iov = &data, m.msg_iovlen = 1, m.msg_control = &parcel, m.msg_controllen = sizeof parcel;
            const ssize_t got = recvmsg(s, &m, MSG_CMSG_CLOEXEC);
            if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            const cmsghdr* const c = got == 1 ? CMSG_FIRSTHDR(&m) : nullptr;
            if (!c || c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS || c->cmsg_len != CMSG_LEN(sizeof(int))) return -1;
            int given = -1;
            std::memcpy(&given, CMSG_DATA(c), sizeof given);
            return given;
        }
    }

    sockaddr_un       address_{};
    socklen_t         length_ = 0; // 0: no turns
    const Time        turn_, patience_;
    Time              pause_, waited_{ 0 }, hostTime_{ 0 };
    Clock::time_point since_{}, again_{};
    int               listen_ = -1;
    int64_t           got_    = 0;
};

} // namespace v79
} // namespace gmx5x

#endif // GMX5X_ORION_V79_TURNS_HPP
