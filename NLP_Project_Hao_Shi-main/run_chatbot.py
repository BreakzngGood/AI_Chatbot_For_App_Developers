# Import your chatbot class here
from my_chatbot import MyChatbot

if __name__ == "__main__":
    
    chatbot = MyChatbot()

    chatbot.greeting()

    response = 'Do you need guidance on the use of App - developer helper? ( yes or no )\n'
    chatbot.delay_display(response)

    if chatbot.user_guidence():
       developer_kind = chatbot.determine_beginner_or_experienced()
       app_kind = chatbot.determine_Android_or_Ios()
       if developer_kind:
            if app_kind:
                chatbot.target_user_Android()
            else:
                hint_text = "The iOS guidence is still under development,still you can use other functions of the chatbot to advance your app development.\n"
                chatbot.delay_display(hint_text)
                instrut_text = "You can always check the instructions by entering 'Instruction', which I highly recommend for the new users\n"
                chatbot.delay_display(instrut_text)
       elif developer_kind == False:
            if app_kind:
                chatbot.Android_experienced_developer()
            else:
                hint_text = "The iOS guidence is still under development,still you can use other functions of the chatbot to advance your app development.\n"
                chatbot.delay_display(hint_text)
                instrut_text = "You can always check the instructions by entering 'Instruction',which I highly recommend for the new users.\n"
                chatbot.delay_display(instrut_text)
    
    chatbot.Daily_App_Recommendations()
    default_response = "How can I help you today ?\n"
    while chatbot.conversation_is_active:
        response = chatbot.respond(default_response)
    
    # chatbot.farewell()