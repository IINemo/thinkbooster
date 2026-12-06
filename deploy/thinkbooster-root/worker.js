// thinkbooster.ai and www.thinkbooster.ai: send visitors to the GitHub repository, as before.
export default {
  fetch() {
    return Response.redirect("https://github.com/IINemo/thinkbooster", 302);
  },
};
